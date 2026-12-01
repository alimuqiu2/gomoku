"""Tkinter interface for stepwise human, search, and PPO-model play."""

from __future__ import annotations

import argparse
import threading
import tkinter as tk
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np

from .agents import ModelAgent, latest_model_checkpoint
from .config import load_config
from .factory import build_agent, build_evaluator
from .game import check_move_win
from .rules import is_forbidden_black_move


HUMAN = "真人"
COUNTERFACTUAL = "反事实 Minimax"
PUCT = "Probe PUCT"
MODEL = "PPO 模型"
CONTROLLERS = (HUMAN, COUNTERFACTUAL, PUCT, MODEL)
SAMPLE_POLICY = "按概率采样"
GREEDY_POLICY = "取最大概率"
RANDOM_SEED = "每局随机"
FIXED_SEED = "固定种子"


@dataclass
class HistoryEntry:
    board: np.ndarray
    player: int
    move: tuple[int, int]
    automatic_reply: bool


class GomokuGUI:
    def __init__(self, root: tk.Tk, config: dict) -> None:
        self.root = root
        self.config = config
        self.board_size = int(config["game"]["board_size"])
        self.win_length = int(config["game"]["win_length"])
        self.cell_size = int(config["gui"]["cell_size"])
        self.ai_delay_ms = int(config["gui"]["ai_delay_ms"])
        self.board = np.zeros((self.board_size, self.board_size), dtype=np.int8)
        self.current_player = 1
        self.finished = False
        self.busy = False
        self.position_revision = 0
        self.request_id = 0
        self.worker_lock = threading.Lock()
        self.history: list[HistoryEntry] = []

        self.evaluator = build_evaluator(config)
        counterfactual_config = deepcopy(config)
        counterfactual_config["search"]["counterfactual_priority"] = True
        counterfactual_config["search"]["expert_mode"] = False
        gui_config = config.get("gui", {})
        configured_seed = gui_config.get("model_seed")
        self.agents = {
            COUNTERFACTUAL: build_agent(
                "rule", counterfactual_config, self.evaluator, 102
            ),
            PUCT: build_agent("puct", config, self.evaluator, 104),
            MODEL: ModelAgent(
                evaluator=self.evaluator,
                sample=gui_config.get("model_sampling", True),
                temperature=gui_config.get("model_temperature", 1.0),
                seed=configured_seed,
            ),
        }
        self.black_type = tk.StringVar(value=HUMAN)
        self.white_type = tk.StringVar(value=COUNTERFACTUAL)
        rules = config.get("rules", {})
        self.forbidden_mode = tk.BooleanVar(
            value=rules.get("forbidden_enabled", False)
        )
        self.status = tk.StringVar(value="")
        self.model_path = tk.StringVar(value="")
        self.model_info = tk.StringVar(value="尚未找到模型")
        self.model_policy = tk.StringVar(
            value=SAMPLE_POLICY
            if gui_config.get("model_sampling", True)
            else GREEDY_POLICY
        )
        self.model_seed_mode = tk.StringVar(
            value=RANDOM_SEED if configured_seed is None else FIXED_SEED
        )
        self.model_seed_value = tk.StringVar(
            value=str(42 if configured_seed is None else configured_seed)
        )
        self._select_default_model()
        self._build_widgets()
        self._draw_board()
        self._set_turn_status()

    @property
    def project_root(self) -> Path:
        return Path(__file__).resolve().parents[1]

    def _resolve_path(self, value: str | Path) -> Path:
        path = Path(value).expanduser()
        if path.is_absolute():
            return path.resolve()
        local = (Path.cwd() / path).resolve()
        return local if local.exists() else (self.project_root / path).resolve()

    def _select_default_model(self) -> None:
        gui = self.config.get("gui", {})
        configured = gui.get("model_checkpoint")
        if configured:
            checkpoint = self._resolve_path(str(configured))
        else:
            directory = self._resolve_path(gui.get("model_directory", "models"))
            checkpoint = latest_model_checkpoint(directory)
        if checkpoint is not None:
            self.model_path.set(str(checkpoint))
            self.model_info.set(f"待加载：{checkpoint.name}")

    def _build_widgets(self) -> None:
        self.root.title("五子棋 · 步进对局")
        self.root.configure(bg="#F2EEE6")
        self.root.resizable(False, False)
        side = self.cell_size * (self.board_size + 1)
        self.canvas = tk.Canvas(
            self.root,
            width=side,
            height=side,
            bg="#D9A85F",
            highlightthickness=1,
            highlightbackground="#8A6031",
        )
        self.canvas.grid(row=0, column=0, padx=(14, 8), pady=14)
        self.canvas.bind("<Button-1>", self._on_click)

        panel = ttk.Frame(self.root, padding=(8, 12, 14, 12))
        panel.grid(row=0, column=1, sticky="ns")

        players = ttk.LabelFrame(panel, text="双方控制", padding=10)
        players.grid(row=0, column=0, sticky="ew")
        ttk.Label(players, text="黑方").grid(row=0, column=0, sticky="w")
        ttk.Combobox(
            players,
            textvariable=self.black_type,
            values=CONTROLLERS,
            state="readonly",
            width=20,
        ).grid(row=1, column=0, sticky="ew", pady=(2, 8))
        ttk.Label(players, text="白方").grid(row=2, column=0, sticky="w")
        ttk.Combobox(
            players,
            textvariable=self.white_type,
            values=CONTROLLERS,
            state="readonly",
            width=20,
        ).grid(row=3, column=0, sticky="ew", pady=(2, 0))

        actions = ttk.LabelFrame(panel, text="对局操作", padding=10)
        actions.grid(row=1, column=0, sticky="ew", pady=(10, 0))
        ttk.Button(actions, text="新对局", command=self.new_game).grid(
            row=0, column=0, sticky="ew"
        )
        ttk.Button(actions, text="步进当前 AI", command=self.step_ai).grid(
            row=1, column=0, sticky="ew", pady=(5, 0)
        )
        ttk.Button(actions, text="悔棋", command=self.undo).grid(
            row=2, column=0, sticky="ew", pady=(5, 0)
        )
        ttk.Checkbutton(
            actions, text="启用黑方禁手", variable=self.forbidden_mode
        ).grid(row=3, column=0, sticky="w", pady=(8, 0))

        substitute = ttk.LabelFrame(panel, text="代替真人决策", padding=10)
        substitute.grid(row=2, column=0, sticky="ew", pady=(10, 0))
        for row, name in enumerate((COUNTERFACTUAL, PUCT, MODEL)):
            ttk.Button(
                substitute,
                text=name,
                command=lambda selected=name: self.substitute(selected),
            ).grid(row=row, column=0, sticky="ew", pady=(0 if row == 0 else 5, 0))

        model = ttk.LabelFrame(panel, text="模型 checkpoint", padding=10)
        model.grid(row=3, column=0, sticky="ew", pady=(10, 0))
        ttk.Entry(model, textvariable=self.model_path, state="readonly", width=24).grid(
            row=0, column=0, sticky="ew"
        )
        ttk.Button(model, text="指定文件…", command=self.choose_model).grid(
            row=1, column=0, sticky="ew", pady=(5, 0)
        )
        sampling = ttk.Frame(model)
        sampling.grid(row=2, column=0, sticky="ew", pady=(7, 0))
        ttk.Combobox(
            sampling,
            textvariable=self.model_policy,
            values=(SAMPLE_POLICY, GREEDY_POLICY),
            state="readonly",
            width=10,
        ).grid(row=0, column=0, sticky="w")
        seed_mode = ttk.Combobox(
            sampling,
            textvariable=self.model_seed_mode,
            values=(RANDOM_SEED, FIXED_SEED),
            state="readonly",
            width=8,
        )
        seed_mode.grid(row=0, column=1, sticky="w", padx=(5, 0))
        seed_mode.bind("<<ComboboxSelected>>", self._update_seed_entry_state)
        self.seed_entry = ttk.Entry(
            sampling, textvariable=self.model_seed_value, width=7
        )
        self.seed_entry.grid(row=0, column=2, sticky="w", padx=(5, 0))
        ttk.Button(model, text="应用决策设置", command=self.apply_model_settings).grid(
            row=3, column=0, sticky="ew", pady=(5, 0)
        )
        ttk.Label(model, textvariable=self.model_info, wraplength=220).grid(
            row=4, column=0, sticky="w", pady=(5, 0)
        )
        self._update_seed_entry_state()

        ttk.Label(panel, textvariable=self.status, wraplength=240).grid(
            row=4, column=0, sticky="w", pady=(14, 0)
        )
        panel.columnconfigure(0, weight=1)
        players.columnconfigure(0, weight=1)
        actions.columnconfigure(0, weight=1)
        substitute.columnconfigure(0, weight=1)
        model.columnconfigure(0, weight=1)

    def _controller(self, player: int) -> str:
        return self.black_type.get() if player == 1 else self.white_type.get()

    def _turn_text(self) -> str:
        color = "黑方" if self.current_player == 1 else "白方"
        return f"{color}行棋 · 第 {len(self.history) + 1} 手 · {self._controller(self.current_player)}"

    def _set_turn_status(self) -> None:
        if not self.finished and not self.busy:
            self.status.set(self._turn_text())

    def _draw_board(self) -> None:
        self.canvas.delete("all")
        offset = self.cell_size
        end = self.cell_size * self.board_size
        line_color = "#65451F"
        for index in range(self.board_size):
            coordinate = offset + index * self.cell_size
            self.canvas.create_line(offset, coordinate, end, coordinate, fill=line_color)
            self.canvas.create_line(coordinate, offset, coordinate, end, fill=line_color)

        letters = "ABCDEFGHJKLMNOPQRSTUVWXYZ"
        for index in range(self.board_size):
            coordinate = offset + index * self.cell_size
            label = letters[index] if index < len(letters) else str(index + 1)
            self.canvas.create_text(coordinate, offset * 0.42, text=label, fill="#593C1D")
            self.canvas.create_text(offset * 0.42, coordinate, text=str(index + 1), fill="#593C1D")

        if self.board_size == 15:
            for row in (3, 7, 11):
                for col in (3, 7, 11):
                    x = offset + col * self.cell_size
                    y = offset + row * self.cell_size
                    self.canvas.create_oval(x - 3, y - 3, x + 3, y + 3, fill=line_color, outline="")

        radius = self.cell_size * 0.4
        last_move = self.history[-1].move if self.history else None
        for row, col in np.argwhere(self.board != 0):
            center_x = offset + col * self.cell_size
            center_y = offset + row * self.cell_size
            black = self.board[row, col] == 1
            self.canvas.create_oval(
                center_x - radius,
                center_y - radius,
                center_x + radius,
                center_y + radius,
                fill="#171717" if black else "#F7F5EF",
                outline="#050505" if black else "#77736B",
                width=1,
            )
            if last_move == (int(row), int(col)):
                marker = max(3, int(self.cell_size * 0.09))
                self.canvas.create_oval(
                    center_x - marker,
                    center_y - marker,
                    center_x + marker,
                    center_y + marker,
                    fill="#E34B42",
                    outline="",
                )

    def new_game(self) -> None:
        self.request_id += 1
        self.position_revision += 1
        self.board.fill(0)
        self.current_player = 1
        self.finished = False
        self.busy = False
        self.history.clear()
        self.agents[MODEL].reset_rng()
        self._draw_board()
        self._set_turn_status()

    def _update_seed_entry_state(self, _event=None) -> None:
        state = "normal" if self.model_seed_mode.get() == FIXED_SEED else "disabled"
        self.seed_entry.configure(state=state)

    def _model_seed(self) -> int | None:
        if self.model_seed_mode.get() == RANDOM_SEED:
            return None
        try:
            value = int(self.model_seed_value.get())
        except ValueError as error:
            raise ValueError("固定随机种子必须是整数") from error
        if not 0 <= value < 2**63:
            raise ValueError("固定随机种子必须在 0 到 2^63-1 之间")
        return value

    def apply_model_settings(self, *, show_status: bool = True) -> None:
        if self.busy:
            if show_status:
                self.status.set("模型正在决策，请在本步完成后修改设置")
            return
        sample = self.model_policy.get() == SAMPLE_POLICY
        seed = self._model_seed()
        agent: ModelAgent = self.agents[MODEL]
        agent.configure_sampling(sample=sample, seed=seed)
        if show_status:
            policy = "概率采样" if sample else "最大概率"
            seed_text = "每局重新随机" if seed is None else f"固定种子 {seed}"
            self.status.set(f"模型决策：{policy} · {seed_text}")

    def choose_model(self) -> None:
        initial = self.model_path.get()
        filename = filedialog.askopenfilename(
            title="选择 PPO checkpoint",
            initialdir=str(Path(initial).parent if initial else self.project_root / "models"),
            filetypes=(
                ("PyTorch checkpoint", "*.pt *.pth *.ckpt"),
                ("所有文件", "*.*"),
            ),
        )
        if not filename:
            return
        path = str(Path(filename).resolve())
        self.model_path.set(path)
        agent: ModelAgent = self.agents[MODEL]
        if agent.checkpoint is None or agent.checkpoint != Path(path):
            agent.unload()
        self.model_info.set(f"待加载：{Path(path).name}")
        self.status.set("已选择模型；首次使用时自动加载")

    def _on_click(self, event: tk.Event) -> None:
        if self.finished or self.busy or self._controller(self.current_player) != HUMAN:
            return
        col = round(event.x / self.cell_size) - 1
        row = round(event.y / self.cell_size) - 1
        if 0 <= row < self.board_size and 0 <= col < self.board_size:
            if self.board[row, col] == 0:
                self._apply_move((row, col), human_decision=True)

    def _apply_move(
        self,
        move: tuple[int, int],
        *,
        human_decision: bool,
        automatic_reply: bool = False,
    ) -> None:
        row, col = move
        if not (0 <= row < self.board_size and 0 <= col < self.board_size):
            self.status.set("当前策略没有返回合法动作")
            return
        if self.board[row, col] != 0:
            self.status.set("该位置已有棋子")
            return
        if (
            self.forbidden_mode.get()
            and self.current_player == 1
            and is_forbidden_black_move(self.board, row, col)
        ):
            self.status.set("该落点属于黑方禁手")
            return
        self.history.append(
            HistoryEntry(
                self.board.copy(), self.current_player, move, automatic_reply
            )
        )
        player = self.current_player
        self.board[row, col] = player
        self.position_revision += 1
        self._draw_board()
        if check_move_win(self.board, row, col, player, self.win_length):
            self.finished = True
            self.status.set(f"{'黑方' if player == 1 else '白方'}获胜 · 共 {len(self.history)} 手")
            return
        if not np.any(self.board == 0):
            self.finished = True
            self.status.set("和棋")
            return
        self.current_player = 3 - player
        self._set_turn_status()
        if human_decision and self._controller(self.current_player) != HUMAN:
            revision = self.position_revision
            self.root.after(
                self.ai_delay_ms,
                lambda: self._automatic_response(revision),
            )

    def _automatic_response(self, revision: int) -> None:
        if (
            revision != self.position_revision
            or self.finished
            or self.busy
            or self._controller(self.current_player) == HUMAN
        ):
            return
        self._request_agent_move(
            self._controller(self.current_player),
            human_decision=False,
            automatic_reply=True,
        )

    def _configure_search_rules(self, agent_name: str) -> None:
        forbidden = self.forbidden_mode.get()
        rules = self.config.get("rules", {})
        self.evaluator.black_value_weight = float(
            rules.get("forbidden_black_value_weight", 0.8)
            if forbidden
            else rules.get("normal_black_value_weight", 1.0)
        )
        if agent_name == COUNTERFACTUAL:
            self.agents[agent_name].search.forbidden_enabled = forbidden
        elif agent_name == PUCT:
            self.agents[agent_name].search.forbidden_enabled = forbidden

    def _model_request_settings(self) -> tuple[Path, bool, int | None, bool]:
        path_value = self.model_path.get()
        if not path_value:
            raise FileNotFoundError(
                "models 文件夹中没有 checkpoint，请先用“指定文件”选择模型"
            )
        return (
            Path(path_value).resolve(),
            self.model_policy.get() == SAMPLE_POLICY,
            self._model_seed(),
            self.forbidden_mode.get(),
        )

    def _ensure_model(
        self,
        path: Path,
        requested_sample: bool,
        requested_seed: int | None,
        forbidden_enabled: bool,
    ) -> ModelAgent:
        agent: ModelAgent = self.agents[MODEL]
        if agent.sample != requested_sample or agent.seed != requested_seed:
            agent.configure_sampling(sample=requested_sample, seed=requested_seed)
        if not agent.loaded or agent.checkpoint != path:
            agent.load_checkpoint(path)
        if (
            agent.forbidden_enabled is not None
            and agent.forbidden_enabled != forbidden_enabled
        ):
            model_rule = "禁手" if agent.forbidden_enabled else "无禁手"
            game_rule = "禁手" if forbidden_enabled else "无禁手"
            raise ValueError(f"模型按{model_rule}训练，但当前对局为{game_rule}模式")
        return agent

    def _request_agent_move(
        self,
        agent_name: str,
        *,
        human_decision: bool,
        automatic_reply: bool = False,
    ) -> None:
        if self.busy or self.finished:
            return
        if not self.worker_lock.acquire(blocking=False):
            self.status.set("上一项搜索仍在结束中，请稍候")
            return
        try:
            self._configure_search_rules(agent_name)
            model_settings = (
                self._model_request_settings() if agent_name == MODEL else None
            )
        except Exception as error:
            self.worker_lock.release()
            messagebox.showerror("模型设置错误", str(error))
            self._set_turn_status()
            return
        self.busy = True
        self.request_id += 1
        request_id = self.request_id
        revision = self.position_revision
        player = self.current_player
        board = self.board.copy()
        last_move = self.history[-1].move if self.history else (-1, -1)
        self.status.set(f"{agent_name} 正在思考…")

        def worker() -> None:
            try:
                agent = (
                    self._ensure_model(*model_settings)
                    if model_settings is not None
                    else self.agents[agent_name]
                )
                if getattr(agent, "uses_last_moves", False):
                    move = agent.select_moves(board, player, last_move)
                else:
                    move = agent.select_moves(board, player)
                resolved = tuple(int(value) for value in move)
                self.root.after(0, lambda: finish(resolved))
            except Exception as error:  # GUI boundary: report rather than crash.
                self.root.after(0, lambda caught=error: fail(caught))
            finally:
                self.worker_lock.release()

        def is_current() -> bool:
            return (
                request_id == self.request_id
                and revision == self.position_revision
                and player == self.current_player
            )

        def finish(move: tuple[int, int]) -> None:
            if not is_current():
                return
            self.busy = False
            if agent_name == MODEL:
                agent: ModelAgent = self.agents[MODEL]
                suffix = f"，iteration {agent.iteration}" if agent.iteration is not None else ""
                self.model_info.set(f"已加载：{agent.checkpoint.name}{suffix}")
            self._apply_move(
                move,
                human_decision=human_decision,
                automatic_reply=automatic_reply,
            )

        def fail(error: Exception) -> None:
            if not is_current():
                return
            self.busy = False
            messagebox.showerror("策略执行失败", str(error))
            self._set_turn_status()

        threading.Thread(target=worker, daemon=True).start()

    def step_ai(self) -> None:
        controller = self._controller(self.current_player)
        if controller == HUMAN:
            self.status.set("当前由真人控制；可落子或使用下方的代替决策")
            return
        self._request_agent_move(controller, human_decision=False)

    def substitute(self, agent_name: str) -> None:
        if self._controller(self.current_player) != HUMAN:
            self.status.set("代替决策只适用于当前由真人控制的一方")
            return
        self._request_agent_move(agent_name, human_decision=True)

    def undo(self) -> None:
        if self.busy or not self.history:
            return
        entry = self.history.pop()
        target = entry
        if entry.automatic_reply and self.history:
            target = self.history.pop()
        self.board = target.board.copy()
        self.current_player = target.player
        self.finished = False
        self.request_id += 1
        self.position_revision += 1
        self._draw_board()
        self._set_turn_status()


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the Gomoku GUI")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    root = tk.Tk()
    GomokuGUI(root, load_config(args.config))
    root.mainloop()


if __name__ == "__main__":
    main()
