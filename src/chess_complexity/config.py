"""Typed TOML configuration for the active project codebase."""

from __future__ import annotations

import math
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, TypeVar

from chess_complexity.paths import ProjectPaths, find_project_root, resolve_project_path


class ConfigError(ValueError):
    """Raised when a project configuration is incomplete or internally inconsistent."""


def validate_checkpoint_filename(name: str) -> None:
    if (not name or name in {".", ".."} or any(c in name for c in '/\\:')
            or Path(name).suffix.lower() not in {".pkl", ".pickle"}):
        raise ConfigError("checkpoint_filename must be a plain .pkl/.pickle filename.")


KNOWN_FEN_FEATURE_GROUPS = frozenset(
    {
        "material_piece_count", "mobility", "castling_king_history", "center_pawn_structure",
        "loose_hanging_material", "captures_contact", "checks_king_danger", "tactical_motifs",
        "king_adjacent_hanging", "queen_activity", "passed_pawns", "heavy_piece_infiltration",
        "game_progress", "direct_threats", "king_escape", "open_file_pressure", "phase_flags",
        "move_safety", "static_exchange", "choice_difficulty", "forcing_threats", "sound_tactics",
        "pawn_races",
    }
)


@dataclass(frozen=True)
class SplitConfig:
    train_games: int
    calibration_games: int
    test_games: int
    random_seed: int

    @property
    def total_games(self) -> int:
        return self.train_games + self.calibration_games + self.test_games


@dataclass(frozen=True)
class FeatureConfig:
    use_fen: bool
    use_clock: bool
    use_eval_stats: bool
    checkpoint_filename: str
    fen_feature_groups: tuple[str, ...]
    eval_top_j: int
    eval_mate_pawns: float
    forced_line_gap_pawns: float
    use_ratings: bool = False
    use_maia: bool = False
    use_maia_stockfish: bool = False


@dataclass(frozen=True)
class TrainingFeatures:
    """Select existing predictors. Omitted switches inherit what the inputs supply."""

    use_fen: bool | None = None
    use_maia: bool | None = None
    use_ratings: bool | None = None
    use_clock: bool | None = None
    use_stockfish: bool | None = None
    use_maia_stockfish: bool | None = None
    use_history: bool = False

    def __post_init__(self) -> None:
        for key, value in asdict(self).items():
            if (value is not None or key == "use_history") and not isinstance(value, bool):
                raise ConfigError(f"[training_features].{key} must be a boolean.")


@dataclass(frozen=True)
class HistoryConfig:
    previous_positions: int = 5
    same_player_only: bool = False
    use_all_features: bool = False
    historical_fen_feature_groups: tuple[str, ...] = (
        "mobility", "checks_king_danger", "direct_threats",
        "move_safety", "choice_difficulty", "sound_tactics",
    )

    @classmethod
    def from_dict(cls, settings: dict[str, Any]) -> HistoryConfig:
        unknown = settings.keys() - vars(cls()).keys()
        if unknown:
            raise ConfigError(f"Unknown [history] settings: {', '.join(sorted(unknown))}.")
        settings = dict(settings)
        if "historical_fen_feature_groups" in settings:
            groups = settings["historical_fen_feature_groups"]
            if not isinstance(groups, (tuple, list)) or not all(isinstance(g, str) for g in groups):
                raise ConfigError("history.historical_fen_feature_groups must be a list of names.")
            settings["historical_fen_feature_groups"] = tuple(groups)
        return cls(**settings)

    def __post_init__(self) -> None:
        if type(self.previous_positions) is not int or self.previous_positions < 1:
            raise ConfigError("history.previous_positions must be a positive integer.")
        if not isinstance(self.same_player_only, bool) or not isinstance(self.use_all_features, bool):
            raise ConfigError("history.same_player_only and history.use_all_features must be booleans.")
        groups = self.historical_fen_feature_groups
        if not self.use_all_features:
            if not groups or len(groups) != len(set(groups)):
                raise ConfigError("history.historical_fen_feature_groups must be nonempty and unique.")
            unknown = set(groups) - KNOWN_FEN_FEATURE_GROUPS
            if unknown:
                raise ConfigError(f"Unknown historical FEN groups: {', '.join(sorted(unknown))}.")

    @property
    def offsets(self) -> range:
        step = 2 if self.same_player_only else 1
        return range(step, self.previous_positions * step + 1, step)


@dataclass(frozen=True)
class TargetBand:
    name: str
    minimum: float | None
    maximum: float | None
    decision_threshold: float


@dataclass(frozen=True)
class TargetConfig:
    regression_cpl_cap_pawns: float
    bands: tuple[TargetBand, ...]


@dataclass(frozen=True)
class ModelConfig:
    family: str
    classification_strategy: str
    calibration_method: str
    regression_tuning_trials: int
    classifier_tuning_trials: int
    classifier_tuning_objective: str
    tuning_enabled: bool
    hist_gradient_boosting_max_iter: int
    hist_gradient_boosting_learning_rate: float
    hist_gradient_boosting_max_leaf_nodes: int
    hist_gradient_boosting_min_samples_leaf: int


@dataclass(frozen=True)
class RuntimeConfig:
    log_level: str
    worker_threads: int
    device: str


@dataclass(frozen=True)
class ProjectConfig:
    source_file: Path
    name: str
    random_seed: int
    paths: ProjectPaths
    sample_games: int
    sample_games_randomly: bool
    game_pool_random_seed: int
    chunk_rows: int
    training_row_selector_column: str | None
    maia_context_csv: Path | None
    split: SplitConfig
    features: FeatureConfig
    targets: TargetConfig
    model: ModelConfig
    runtime: RuntimeConfig
    training_features: TrainingFeatures = TrainingFeatures()
    history: HistoryConfig = HistoryConfig()
    source_format: str = "moves"


def _section(raw: dict[str, Any], name: str) -> dict[str, Any]:
    value = raw.get(name)
    if not isinstance(value, dict):
        raise ConfigError(f"Missing or invalid [{name}] section.")
    return value


def _required(section: dict[str, Any], key: str, section_name: str) -> Any:
    if key not in section:
        raise ConfigError(f"Missing required setting [{section_name}].{key}.")
    return section[key]


_Setting = TypeVar("_Setting", bool, int)


def _typed_setting(
    section: dict[str, Any], key: str, section_name: str,
    expected_type: type[_Setting], default: _Setting | None = None,
) -> _Setting:
    value = _required(section, key, section_name) if default is None else section.get(key, default)
    if type(value) is not expected_type:
        type_name = "boolean" if expected_type is bool else "integer"
        raise ConfigError(f"[{section_name}].{key} must be a TOML {type_name}.")
    return value


def load_config(
    config_path: str | Path = "configs/default.toml",
    *,
    project_root: Path | None = None,
) -> ProjectConfig:
    """Load project configuration, resolving all paths from the project root."""

    root = (project_root or find_project_root()).resolve()
    source_file = resolve_project_path(config_path, root)
    if not source_file.is_file():
        raise ConfigError(f"Configuration file does not exist: {source_file}")

    with source_file.open("rb") as handle:
        raw = tomllib.load(handle)

    project = _section(raw, "project")
    paths = _section(raw, "paths")
    data = _section(raw, "data")
    split = _section(raw, "split")
    features = _section(raw, "features")
    for key in ("use_fen", "use_clock", "use_eval_stats", "use_ratings", "use_maia", "use_maia_stockfish"):
        if key in features and not isinstance(features[key], bool):
            raise ConfigError(f"[features].{key} must be a boolean.")
    switches = _section(raw, "training_features") if "training_features" in raw else {}
    unknown = switches.keys() - asdict(TrainingFeatures()).keys()
    if unknown:
        raise ConfigError(f"Unknown [training_features] settings: {', '.join(sorted(unknown))}.")
    targets = _section(raw, "targets")
    model = _section(raw, "model")
    runtime = _section(raw, "runtime")

    raw_bands = targets.get("bands")
    if not isinstance(raw_bands, list) or not raw_bands:
        raise ConfigError("[targets] must define at least one [[targets.bands]] entry.")

    bands = tuple(
        TargetBand(
            name=str(_required(item, "name", "targets.bands")),
            minimum=float(item["minimum"]) if "minimum" in item else None,
            maximum=float(item["maximum"]) if "maximum" in item else None,
            decision_threshold=float(
                _required(item, "decision_threshold", "targets.bands")
            ),
        )
        for item in raw_bands
    )

    project_paths = ProjectPaths(
        project_root=root,
        data_csv=resolve_project_path(_required(paths, "data_csv", "paths"), root),
        results_dir=resolve_project_path(_required(paths, "results_dir", "paths"), root),
        model_runs_dir=resolve_project_path(
            _required(paths, "model_runs_dir", "paths"), root
        ),
        fen_search_dir=resolve_project_path(
            _required(paths, "fen_search_dir", "paths"), root
        ),
        logs_dir=resolve_project_path(_required(paths, "logs_dir", "paths"), root),
    )

    config = ProjectConfig(
        source_file=source_file,
        name=str(_required(project, "name", "project")),
        random_seed=_typed_setting(project, "random_seed", "project", int),
        paths=project_paths,
        sample_games=_typed_setting(data, "sample_games", "data", int),
        sample_games_randomly=_typed_setting(data, "sample_games_randomly", "data", bool),
        game_pool_random_seed=_typed_setting(data, "game_pool_random_seed", "data", int),
        chunk_rows=_typed_setting(data, "chunk_rows", "data", int),
        source_format=data.get("source_format", "moves"),
        training_row_selector_column=(
            str(data["training_row_selector_column"])
            if data.get("training_row_selector_column") is not None else None
        ),
        maia_context_csv=(
            resolve_project_path(str(data["maia_context_csv"]), root)
            if data.get("maia_context_csv") is not None else None
        ),
        training_features=TrainingFeatures(**switches),
        history=HistoryConfig.from_dict(_section(raw, "history") if "history" in raw else {}),
        split=SplitConfig(
            train_games=_typed_setting(split, "train_games", "split", int),
            calibration_games=_typed_setting(split, "calibration_games", "split", int),
            test_games=_typed_setting(split, "test_games", "split", int),
            random_seed=_typed_setting(split, "random_seed", "split", int),
        ),
        features=FeatureConfig(
            use_fen=_typed_setting(features, "use_fen", "features", bool),
            use_clock=_typed_setting(features, "use_clock", "features", bool),
            use_eval_stats=_typed_setting(features, "use_eval_stats", "features", bool),
            use_ratings=features.get("use_ratings", False),
            use_maia=features.get("use_maia", False),
            use_maia_stockfish=features.get("use_maia_stockfish", False),
            checkpoint_filename=str(
                _required(features, "checkpoint_filename", "features")
            ),
            fen_feature_groups=tuple(
                str(value)
                for value in _required(features, "fen_feature_groups", "features")
            ),
            eval_top_j=_typed_setting(features, "eval_top_j", "features", int),
            eval_mate_pawns=float(_required(features, "eval_mate_pawns", "features")),
            forced_line_gap_pawns=float(
                _required(features, "forced_line_gap_pawns", "features")
            ),
        ),
        targets=TargetConfig(
            regression_cpl_cap_pawns=float(
                _required(targets, "regression_cpl_cap_pawns", "targets")
            ),
            bands=bands,
        ),
        model=ModelConfig(
            family=str(model.get("family", "hist-gradient-boosting")),
            classification_strategy=str(model.get("classification_strategy", "multiclass")),
            calibration_method=str(
                _required(model, "calibration_method", "model")
            ),
            regression_tuning_trials=_typed_setting(model, "regression_tuning_trials", "model", int),
            classifier_tuning_trials=_typed_setting(model, "classifier_tuning_trials", "model", int),
            classifier_tuning_objective=str(
                _required(model, "classifier_tuning_objective", "model")
            ),
            tuning_enabled=_typed_setting(model, "tuning_enabled", "model", bool, False),
            hist_gradient_boosting_max_iter=_typed_setting(
                model, "hist_gradient_boosting_max_iter", "model", int, 100,
            ),
            hist_gradient_boosting_learning_rate=float(
                model.get("hist_gradient_boosting_learning_rate", 0.1)
            ),
            hist_gradient_boosting_max_leaf_nodes=_typed_setting(
                model, "hist_gradient_boosting_max_leaf_nodes", "model", int, 31,
            ),
            hist_gradient_boosting_min_samples_leaf=_typed_setting(
                model, "hist_gradient_boosting_min_samples_leaf", "model", int, 20,
            ),
        ),
        runtime=RuntimeConfig(
            log_level=str(_required(runtime, "log_level", "runtime")).upper(),
            worker_threads=_typed_setting(runtime, "worker_threads", "runtime", int),
            device=str(_required(runtime, "device", "runtime")).lower(),
        ),
    )
    validate_config(config)
    return config


def validate_config(config: ProjectConfig, *, require_data: bool = False) -> None:
    """Validate structural invariants without loading a source dataset."""

    validate_checkpoint_filename(config.features.checkpoint_filename)
    if config.source_format not in ("moves", "maia_stockfish"):
        raise ConfigError("data.source_format must be 'moves' or 'maia_stockfish'.")
    if config.source_format == "maia_stockfish":
        if config.features.use_eval_stats and not 2 <= config.features.eval_top_j <= 5:
            raise ConfigError("The scored CSV supports eval_top_j between 2 and 5.")
        if config.sample_games != config.split.total_games:
            raise ConfigError("Scored CSV sample_games must match the configured split total.")
        if config.training_row_selector_column is not None or config.maia_context_csv is not None:
            raise ConfigError("Scored CSVs supply their own eligibility and Maia context.")
    elif config.features.use_maia or config.features.use_maia_stockfish or config.features.use_ratings:
        raise ConfigError("Direct Maia and rating extraction requires data.source_format = 'maia_stockfish'.")
    if not all(math.isfinite(v) for v in (
        config.targets.regression_cpl_cap_pawns, config.features.eval_mate_pawns,
        config.features.forced_line_gap_pawns, config.model.hist_gradient_boosting_learning_rate,
    )):
        raise ConfigError("Numeric configuration settings must be finite.")
    if config.runtime.device != "cpu":
        raise ConfigError("Only CPU execution is currently supported.")
    if config.sample_games <= 0:
        raise ConfigError("data.sample_games must be positive.")
    if config.chunk_rows <= 0:
        raise ConfigError("data.chunk_rows must be positive.")
    if config.training_row_selector_column is not None and not config.training_row_selector_column.strip():
        raise ConfigError("data.training_row_selector_column must be nonempty when provided.")
    if config.maia_context_csv is not None and not config.maia_context_csv.is_relative_to(config.paths.project_root):
        raise ConfigError("data.maia_context_csv must stay within the project.")
    if not config.features.fen_feature_groups:
        raise ConfigError("features.fen_feature_groups must not be empty.")
    if config.training_features.use_history:
        if not config.features.use_fen:
            raise ConfigError("History requires a checkpoint extracted with [features].use_fen = true.")
        missing = set(config.history.historical_fen_feature_groups) - set(config.features.fen_feature_groups)
        if missing and not config.history.use_all_features:
            raise ConfigError(f"Historical FEN groups missing from extraction: {', '.join(sorted(missing))}.")
    if len(config.features.fen_feature_groups) != len(set(config.features.fen_feature_groups)):
        raise ConfigError("features.fen_feature_groups must be unique.")
    unknown_groups = sorted(set(config.features.fen_feature_groups) - KNOWN_FEN_FEATURE_GROUPS)
    if unknown_groups:
        raise ConfigError(f"Unknown FEN feature groups: {', '.join(unknown_groups)}.")
    if config.features.eval_top_j <= 0 or config.features.eval_mate_pawns <= 0:
        raise ConfigError("Evaluation extraction settings must be positive.")
    if min(
        config.split.train_games,
        config.split.calibration_games,
        config.split.test_games,
    ) <= 0:
        raise ConfigError("All game split counts must be positive.")
    if config.split.total_games > config.sample_games:
        raise ConfigError(
            "The train, calibration, and test game counts cannot exceed data.sample_games."
        )
    if config.targets.regression_cpl_cap_pawns <= 0:
        raise ConfigError("targets.regression_cpl_cap_pawns must be positive.")
    supported_families = {
        "dummy", "linear", "hist-gradient-boosting", "extra-trees", "random-forest",
        "lightgbm", "catboost", "xgboost",
    }
    if config.model.family not in supported_families:
        raise ConfigError(
            "model.family must be one of: " + ", ".join(sorted(supported_families)) + "."
        )
    if config.model.classification_strategy not in {"multiclass", "one-vs-rest"}:
        raise ConfigError("model.classification_strategy must be 'multiclass' or 'one-vs-rest'.")
    if config.model.calibration_method != "sigmoid":
        raise ConfigError("M1-T03 supports only model.calibration_method = 'sigmoid'.")
    if config.model.tuning_enabled and (
        config.model.family != "lightgbm" or config.model.classification_strategy != "multiclass"
    ):
        raise ConfigError("M1-T05 tuning supports only LightGBM multiclass classification.")
    if min(
        config.model.hist_gradient_boosting_max_iter,
        config.model.hist_gradient_boosting_max_leaf_nodes,
        config.model.hist_gradient_boosting_min_samples_leaf,
    ) <= 0 or config.model.hist_gradient_boosting_learning_rate <= 0:
        raise ConfigError("HistGradientBoosting settings must be positive.")
    if config.runtime.worker_threads <= 0:
        raise ConfigError("runtime.worker_threads must be positive.")
    if config.runtime.log_level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
        raise ConfigError(f"Unsupported runtime.log_level: {config.runtime.log_level}")

    names = [band.name for band in config.targets.bands]
    if len(names) != 5:
        raise ConfigError("Exactly five exclusive CPL bands are required.")
    if len(names) != len(set(names)):
        raise ConfigError("CPL band names must be unique.")

    previous_upper: float | None = None
    for index, band in enumerate(config.targets.bands):
        if any(value is not None and not math.isfinite(value)
               for value in (band.minimum, band.maximum)):
            raise ConfigError("CPL bounds must be finite when specified.")
        if index < len(names) - 1 and band.maximum is None:
            raise ConfigError("Only the final CPL band may have no maximum.")
        if not 0 < band.decision_threshold < 1:
            raise ConfigError(
                f"Decision threshold for {band.name} must be between 0 and 1."
            )
        if index == 0 and band.minimum is not None:
            raise ConfigError("The first CPL band must have no minimum.")
        if index > 0 and band.minimum != previous_upper:
            raise ConfigError(f"CPL bands are not contiguous before {band.name}.")
        if (
            band.maximum is not None
            and band.minimum is not None
            and band.maximum <= band.minimum
        ):
            raise ConfigError(f"Invalid CPL bounds for {band.name}.")
        previous_upper = band.maximum

    if previous_upper is not None:
        raise ConfigError("The final CPL band must have no maximum.")

    root = config.paths.project_root
    for directory in config.paths.output_directories:
        if not directory.is_relative_to(root):
            raise ConfigError(f"Output path must stay within the project: {directory}")

    if require_data and not config.paths.data_csv.is_file():
        raise ConfigError(f"Configured dataset does not exist: {config.paths.data_csv}")
    if require_data and config.maia_context_csv is not None and not config.maia_context_csv.is_file():
        raise ConfigError(f"Configured Maia context does not exist: {config.maia_context_csv}")
