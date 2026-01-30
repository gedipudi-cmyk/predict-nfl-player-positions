from __future__ import annotations

import re
from pathlib import Path
from typing import Tuple, List, Dict

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import HistGradientBoostingRegressor
import joblib


SCRIPT_DIR = Path(__file__).resolve().parent
INPUTS_DIR = SCRIPT_DIR / "inputs"
OUTPUTS_DIR = SCRIPT_DIR / "outputs"

TRAIN_INPUT_GLOB = "input_*.csv"
TRAIN_OUTPUT_GLOB = "output_*.csv"

DT = 0.1

MODEL_DX_PATH = SCRIPT_DIR / "model_dx.joblib"
MODEL_DY_PATH = SCRIPT_DIR / "model_dy.joblib"

EVAL_PRED_PATH = SCRIPT_DIR / "eval_predictions.csv"
EVAL_RMSE_PATH = SCRIPT_DIR / "rmse_summary.csv"


# -----------------------------
# Helpers
# -----------------------------
def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {}
    pairs = [("gameId", "game_id"), ("playId", "play_id"), ("nflId", "nfl_id"), ("frameId", "frame_id")]
    for old, new in pairs:
        if old in df.columns and new not in df.columns:
            rename_map[old] = new
    if rename_map:
        df = df.rename(columns=rename_map)
    return df


def height_to_inches(h: object) -> float:
    if pd.isna(h):
        return np.nan
    s = str(h).strip()
    m = re.match(r"^(\d+)\s*-\s*(\d+)$", s)
    if not m:
        return np.nan
    return float(int(m.group(1)) * 12 + int(m.group(2)))


def add_angle_features(df: pd.DataFrame, col: str) -> None:
    if col not in df.columns:
        return
    rad = np.deg2rad(pd.to_numeric(df[col], errors="coerce"))
    df[f"{col}_sin"] = np.sin(rad)
    df[f"{col}_cos"] = np.cos(rad)


def find_week_key(path: Path) -> str:
    m = re.search(r"(\d{4}_w\d{2})", path.name)
    return m.group(1) if m else path.stem


def load_week_pairs() -> List[Tuple[str, Path, Path]]:
    in_paths = sorted(INPUTS_DIR.glob(TRAIN_INPUT_GLOB))
    out_paths = sorted(OUTPUTS_DIR.glob(TRAIN_OUTPUT_GLOB))

    if not in_paths or not out_paths:
        raise FileNotFoundError(
            f"Couldn't find training files.\n"
            f"Expected:\n  {INPUTS_DIR}/{TRAIN_INPUT_GLOB}\n  {OUTPUTS_DIR}/{TRAIN_OUTPUT_GLOB}"
        )

    in_map: Dict[str, Path] = {find_week_key(p): p for p in in_paths}
    out_map: Dict[str, Path] = {find_week_key(p): p for p in out_paths}

    keys = sorted(set(in_map.keys()) & set(out_map.keys()))
    if not keys:
        raise RuntimeError("Could not match input/output weeks by filename key like '2023_w01'.")

    return [(k, in_map[k], out_map[k]) for k in keys]


def build_training_frame(input_csv: Path, output_csv: Path) -> pd.DataFrame:

    df_in = normalize_columns(pd.read_csv(input_csv))
    df_out = normalize_columns(pd.read_csv(output_csv))

    required_in = {"game_id", "play_id", "nfl_id", "frame_id", "player_to_predict", "x", "y"}
    required_out = {"game_id", "play_id", "nfl_id", "frame_id", "x", "y"}
    if not required_in.issubset(df_in.columns):
        raise ValueError(f"{input_csv.name} missing: {required_in - set(df_in.columns)}")
    if not required_out.issubset(df_out.columns):
        raise ValueError(f"{output_csv.name} missing: {required_out - set(df_out.columns)}")

    # choose only rhe players that need to be predicted
    pred = df_in[df_in["player_to_predict"] == True].copy()
    if pred.empty:
        return pd.DataFrame()

    # Last pre-throw frame per (game, play, player)
    pred = pred.sort_values(["game_id", "play_id", "nfl_id", "frame_id"])
    init = pred.groupby(["game_id", "play_id", "nfl_id"], as_index=False).tail(1).copy()

    init = init.rename(columns={"x": "x0", "y": "y0"})
    init = init.drop(columns=["player_to_predict"], errors="ignore")

    # Output: future position (X, Y) coords by step
    out = df_out.rename(columns={"frame_id": "step", "x": "x_true", "y": "y_true"})

    merged = out.merge(init, on=["game_id", "play_id", "nfl_id"], how="inner")
    if merged.empty:
        return pd.DataFrame()

    merged["dx"] = merged["x_true"].astype(float) - merged["x0"].astype(float)
    merged["dy"] = merged["y_true"].astype(float) - merged["y0"].astype(float)

    return merged


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "player_height" in df.columns:
        df["player_height_in"] = df["player_height"].map(height_to_inches)

    add_angle_features(df, "dir")
    add_angle_features(df, "o")

    numeric_candidates = [
        "step",
        "absolute_yardline_number",
        "x0", "y0",
        "s", "a",
        "player_weight", "player_height_in",
        "dir_sin", "dir_cos", "o_sin", "o_cos",
        "ball_land_x", "ball_land_y",
        "num_frames_output",
    ]
    cat_candidates = ["play_direction", "player_position", "player_side", "player_role"]

    keep = [c for c in numeric_candidates if c in df.columns] + [c for c in cat_candidates if c in df.columns]
    return df[keep]


def make_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    cat_cols = [c for c in X.columns if c in ("play_direction", "player_position", "player_side", "player_role")]
    num_cols = [c for c in X.columns if c not in cat_cols]

    return ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ],
        remainder="drop",
    )


# Train on weeks except last
# basically last week = "test" week
def train_holdout_last_week() -> None:
    pairs = load_week_pairs()

    # last week excluded from training, pair inpit + output files by week
    val_week, _, _ = pairs[-1]
    train_pairs = pairs[:-1]

    print(f"Using holdout validation week: {val_week}")
    print(f"Training weeks: {len(train_pairs)}")

    chunks = []
    for wk, in_p, out_p in train_pairs:
        df = build_training_frame(in_p, out_p)
        if not df.empty:
            df["week"] = wk
            chunks.append(df)

    train_df = pd.concat(chunks, ignore_index=True)
    X = build_features(train_df)
    y_dx = train_df["dx"].astype(float).to_numpy()
    y_dy = train_df["dy"].astype(float).to_numpy()

    pre = make_preprocessor(X)

    # base = model --> using gradient boost reg
    # can change model params to experiment, maybe integrate random search to find best param combo
    base = HistGradientBoostingRegressor(
        max_depth=8,
        learning_rate=0.06,
        max_iter=400,
        random_state=42,
    )

    model_dx = Pipeline([("pre", pre), ("reg", base)])
    model_dy = Pipeline([("pre", pre), ("reg", base)])

    print(f"Training rows: {len(train_df):,}")
    print("Fitting model_dx...")
    model_dx.fit(X, y_dx)
    print("Fitting model_dy...")
    model_dy.fit(X, y_dy)

    joblib.dump(model_dx, MODEL_DX_PATH)
    joblib.dump(model_dy, MODEL_DY_PATH)
    print("Saved:", MODEL_DX_PATH, MODEL_DY_PATH)


# Evaluate on "test week"
def eval_on_last_week() -> None:
    if not MODEL_DX_PATH.exists() or not MODEL_DY_PATH.exists():
        raise FileNotFoundError("Models not found. Run: python3 'nfl_position.py' train")

    pairs = load_week_pairs()
    val_week, val_in, val_out = pairs[-1]
    print(f"Evaluating on holdout week: {val_week}")

    df_val = build_training_frame(val_in, val_out)
    if df_val.empty:
        raise RuntimeError("Validation dataframe empty. Check your validation files.")

    model_dx = joblib.load(MODEL_DX_PATH)
    model_dy = joblib.load(MODEL_DY_PATH)

    Xv = build_features(df_val)
    dx_pred = model_dx.predict(Xv).astype(float)
    dy_pred = model_dy.predict(Xv).astype(float)

    x0 = df_val["x0"].astype(float).to_numpy()
    y0 = df_val["y0"].astype(float).to_numpy()

    x_pred = x0 + dx_pred
    y_pred = y0 + dy_pred

    x_true = df_val["x_true"].astype(float).to_numpy()
    y_true = df_val["y_true"].astype(float).to_numpy()

    # Metrics
    rmse_x = float(np.sqrt(np.mean((x_pred - x_true) ** 2)))
    rmse_y = float(np.sqrt(np.mean((y_pred - y_true) ** 2)))
    rmse_xy = float(np.sqrt(np.mean((x_pred - x_true) ** 2 + (y_pred - y_true) ** 2)))

    print(f"RMSE_x : {rmse_x:.6f}")
    print(f"RMSE_y : {rmse_y:.6f}")
    print(f"RMSE_xy: {rmse_xy:.6f}")

    # Output CSV with true X,Y position vals + preds + errors
    out = df_val[["game_id", "play_id", "nfl_id", "step"]].copy()
    out["x_true"] = x_true
    out["y_true"] = y_true
    out["x_pred"] = x_pred
    out["y_pred"] = y_pred
    out["sqerr_x"] = (x_pred - x_true) ** 2
    out["sqerr_y"] = (y_pred - y_true) ** 2
    out["sqerr_xy"] = (x_pred - x_true) ** 2 + (y_pred - y_true) ** 2

    # Add the overall RMSEs as constant columns (so they're included in the CSV)
    out["rmse_x_overall"] = rmse_x
    out["rmse_y_overall"] = rmse_y
    out["rmse_xy_overall"] = rmse_xy
    out["val_week"] = val_week

    out.to_csv(EVAL_PRED_PATH, index=False)
    pd.DataFrame([{
        "val_week": val_week,
        "rmse_x": rmse_x,
        "rmse_y": rmse_y,
        "rmse_xy": rmse_xy,
        "n_rows": len(out),
    }]).to_csv(EVAL_RMSE_PATH, index=False)

    print("Wrote:", EVAL_PRED_PATH)
    print("Wrote:", EVAL_RMSE_PATH)


# -----------------------------
# CLI
# -----------------------------
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage:")
        print("  python3 'nfl_position.py' train   # trains on weeks 1..17, holds out week 18")
        print("  python3 'nfl_position.py' eval    # outputs eval_predictions.csv + RMSE")
        raise SystemExit(1)

    cmd = sys.argv[1].strip().lower()
    if cmd == "train":
        train_holdout_last_week()
    elif cmd == "eval":
        eval_on_last_week()
    else:
        raise SystemExit(f"Unknown command: {cmd}")
