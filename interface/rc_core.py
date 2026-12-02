"""
rc_core.py — cópia literal das funções e constantes de main.py necessárias
para a inferência, mais a rotina de carga e a função trace().
Manter em sincronia com main.py. NÃO editar a matemática.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, List, Tuple

import networkx as nx
import numpy as np
import pandas as pd
from scipy.ndimage import shift as ndshift

# ---------------------------------------------------------------------------
# Constantes (cópia literal de main.py — valores finais, após as reatribuições)
# ---------------------------------------------------------------------------
TIME_RESOLUTION = 0.01
THRESHOLD_VOLTAGE = 0
SCALE_VOLTAGE = 11
CURVATURE = 1
IMAGE_THRESHOLD = 90
BETA = 0.76
TAU = 9
K = 766
FINAL_COLS = 10
VOLTAGE = 2.5

# Pré-processamento opcional: centralizar o desenho pelo centro de massa
# antes de binarizar. A rede foi treinada com dígitos do MNIST já centralizados;
# um traço deslocado derruba a acurácia. Desligue só para testes de equivalência
# com imagens que já vêm centralizadas.
CENTER_BY_MASS: bool = True


# ---------------------------------------------------------------------------
# Funções (cópia literal de main.py)
# ---------------------------------------------------------------------------
def IGT_exponent(
    v,
    threshold_voltage=THRESHOLD_VOLTAGE,
    scale_voltage=SCALE_VOLTAGE,
    curvature=CURVATURE,
):
    return np.exp(
        -(
            (np.maximum(0, (np.absolute(v) - threshold_voltage)) / scale_voltage)
            ** curvature
        )
    )


def evolve_IGT(k, v, In_1, beta, tau, time_resolution):
    one_vector = np.ones_like(In_1)
    current_in_infinity = k * (one_vector - IGT_exponent(v))
    return current_in_infinity + (In_1 - current_in_infinity) * np.exp(
        -((time_resolution / tau) ** beta)
    )


def current_to_voltage(
    current_in_infinity,
    k,
    threshold_voltage=THRESHOLD_VOLTAGE,
    scale_voltage=SCALE_VOLTAGE,
    curvature=CURVATURE,
):
    return (
        np.power(
            np.log(1 / np.maximum(1e-9, (1 - (current_in_infinity / k)))),
            1 / curvature,
        )
        * scale_voltage
        + threshold_voltage
    )


def binarize_image(img, threshold=IMAGE_THRESHOLD):
    return (img > threshold).astype(np.ubyte)


def image_to_pulses(
    img,
    intervals=0,
    binarize=True,
    threshold=IMAGE_THRESHOLD,
    dtype=np.uint8,
    mode="LINEAR",
    voltage=VOLTAGE,
):
    # main.py usa apenas o ramo LINEAR; copiamos só ele.
    if mode != "LINEAR":
        raise ValueError("rc_core só suporta mode='LINEAR'")
    pulse_trains = img.flatten()
    if binarize:
        pulse_trains = binarize_image(pulse_trains, threshold)
    zeros = np.zeros((1 + intervals) * len(pulse_trains), dtype=dtype)
    zeros[:: (1 + intervals)] = pulse_trains
    pulse_trains = zeros
    pulse_trains = pulse_trains.reshape(
        (img.shape[0], img.shape[1] * (1 + intervals))
    ).T
    return pulse_trains


# ---------------------------------------------------------------------------
# Pré-processamento: centralização pelo centro de massa (deslocamento inteiro)
# ---------------------------------------------------------------------------
def _center_of_mass(img: np.ndarray) -> Tuple[float, float]:
    """Centro de massa em (row, col) usando os valores em tons de cinza."""
    img = img.astype(np.float64)
    total = img.sum()
    if total <= 0:
        return (img.shape[0] / 2.0, img.shape[1] / 2.0)
    rows = np.arange(img.shape[0])
    cols = np.arange(img.shape[1])
    r = (img.sum(axis=1) @ rows) / total
    c = (img.sum(axis=0) @ cols) / total
    return float(r), float(c)


def center_by_mass(img: np.ndarray) -> Tuple[np.ndarray, Dict[str, int]]:
    """Desloca a imagem (sem interpolar) para que o centro de massa fique em (13.5, 13.5)."""
    r, c = _center_of_mass(img)
    dr = int(round(13.5 - r))
    dc = int(round(13.5 - c))
    if dr == 0 and dc == 0:
        return img, {"dx": 0, "dy": 0}
    shifted = ndshift(
        img.astype(np.float64), shift=(dr, dc), order=0, mode="constant", cval=0.0
    )
    return np.clip(shifted, 0, 255).astype(np.uint8), {"dx": dc, "dy": dr}


# ---------------------------------------------------------------------------
# Carga única
# ---------------------------------------------------------------------------
_ASSETS = Path(__file__).parent / "assets"


def _normalize_reservoir(W: np.ndarray, N: int) -> np.ndarray:
    """Reproduz exatamente a normalização de main.py:
    cada coluna j é dividida pela soma de |W| da coluna j.
    """
    current_state_shape = np.zeros((N, 1))
    sum_matrix = np.ones_like(current_state_shape) @ (
        np.ones_like(current_state_shape).T @ np.abs(W)
    )
    sum_matrix = 1.0 / np.maximum(sum_matrix, 1e-12)
    normalized = sum_matrix * W
    assert np.isfinite(normalized).all(), "normalized_reservoir com valores não-finitos"
    return normalized


def load() -> Dict:
    """Carrega pesos, scaler e normaliza o reservatório. Chamado uma vez."""
    csv_path = _ASSETS / "weight_reservoir_treated.csv"
    pkl_path = _ASSETS / "reservoir_params.pkl"
    if not csv_path.exists() or not pkl_path.exists():
        raise FileNotFoundError(
            f"Arquivos ausentes em {_ASSETS}: {csv_path.name}, {pkl_path.name}"
        )

    weight_reservoir = pd.read_csv(csv_path, header=None).values.astype(np.float64)

    with open(pkl_path, "rb") as f:
        params = pickle.load(f)

    weight_output = np.asarray(params["weight_output"], dtype=np.float64)
    bias_output = np.asarray(params["bias_output"], dtype=np.float64).reshape(-1)
    scaler = params["scaler"]

    N = int(weight_output.shape[1])
    if weight_reservoir.shape != (N, N):
        raise ValueError(
            f"Inconsistência de dimensões: weight_reservoir={weight_reservoir.shape}, "
            f"esperado ({N},{N}) compatível com weight_output.shape={weight_output.shape}"
        )

    # weight_input: primeira e única chamada ao rng com seed=42, mesma ordem de main.py
    rng = np.random.default_rng(seed=42)
    weight_input = rng.normal(0, 1, size=(N, 28)).astype(np.float64)

    normalized_reservoir = _normalize_reservoir(weight_reservoir, N)

    # Layout dos neurônios (spring_layout do grafo dirigido de |W|, seed=42)
    try:
        G = nx.from_numpy_array(np.abs(weight_reservoir), create_using=nx.DiGraph)
        pos = nx.spring_layout(G, seed=42)
        coords = np.array([pos[i] for i in range(N)])
        # normaliza para [0,1]²
        mn = coords.min(axis=0)
        mx = coords.max(axis=0)
        span = mx - mn
        span[span == 0] = 1.0
        layout = ((coords - mn) / span).tolist()
    except Exception:
        # fallback: círculo
        theta = np.linspace(0, 2 * np.pi, N, endpoint=False)
        layout = ((np.stack([np.cos(theta), np.sin(theta)], axis=1) + 1) / 2).tolist()

    # Arestas do reservatório em formato esparso (inclui diagonal)
    src, dst, w = [], [], []
    for j in range(N):
        for i in range(N):
            v = float(normalized_reservoir[i, j])
            if v != 0.0:
                src.append(j)
                dst.append(i)
                w.append(v)

    # Layout em grade determinístico (alternativa legível ao spring_layout
    # quando N é grande e o spring vira um "hairball" sobreposto).
    cols = int(np.ceil(np.sqrt(N)))
    rows = int(np.ceil(N / cols))
    grid = []
    for i in range(N):
        r = i // cols
        c = i % cols
        grid.append([(c + 0.5) / cols, (r + 0.5) / rows])

    return {
        "N": N,
        "weight_reservoir": weight_reservoir,
        "normalized_reservoir": normalized_reservoir,
        "weight_input": weight_input,
        "weight_output": weight_output,
        "bias_output": bias_output,
        "scaler": scaler,
        "layout": layout,
        "layout_grid": grid,  # ← novo
        "reservoir_edges": {"src": src, "dst": dst, "w": w},
    }


# Singleton carregado na inicialização
_NET: Dict | None = None


def get_net() -> Dict:
    global _NET
    if _NET is None:
        _NET = load()
    return _NET


# ---------------------------------------------------------------------------
# Inferência: trace(img28)
# ---------------------------------------------------------------------------
def trace(img28: np.ndarray) -> Dict:
    """Executa o fluxo de TEST do main.py para UMA imagem e devolve o trace completo."""
    net = get_net()
    N = net["N"]
    normalized_reservoir = net["normalized_reservoir"]
    weight_input = net["weight_input"]
    weight_output = net["weight_output"]
    bias_output = net["bias_output"]
    scaler = net["scaler"]

    img = np.asarray(img28, dtype=np.uint8).reshape(28, 28)

    # Pré-processamento opcional
    if CENTER_BY_MASS:
        gray, shift = center_by_mass(img)
    else:
        gray = img.copy()
        shift = {"dx": 0, "dy": 0}

    # Binarização (sem multiplicar por VOLTAGE ainda — guardamos o binário puro)
    binary = binarize_image(gray, IMAGE_THRESHOLD)

    # Pulsos (sem multiplicar por VOLTAGE — o frontend mostra 0/1; a tensão entra no loop)
    pulses_uint8 = image_to_pulses(
        gray, intervals=1, threshold=IMAGE_THRESHOLD, binarize=True, dtype=np.uint8
    )  # shape (56, 28), valores 0/1

    zeros_flush = np.zeros((28, 1), dtype=np.float64)
    state = np.zeros((N, 1), dtype=np.float64)

    states: List[np.ndarray] = []

    # Fase de entrada: 56 passos
    for t in range(56):
        data = (pulses_uint8[t].astype(np.float64).reshape(28, 1)) * VOLTAGE
        result_current = normalized_reservoir @ state
        state = evolve_IGT(
            K,
            current_to_voltage(result_current, K) + (weight_input @ data),
            state,
            BETA,
            TAU,
            TIME_RESOLUTION,
        )
        states.append(state.copy())

    # Fase de flush: 10 passos
    for _ in range(FINAL_COLS):
        result_current = normalized_reservoir @ state
        state = evolve_IGT(
            K,
            current_to_voltage(result_current, K) + (weight_input @ zeros_flush),
            state,
            BETA,
            TAU,
            TIME_RESOLUTION,
        )
        states.append(state.copy())

    states_arr = np.stack(states, axis=0)  # (66, N, 1)
    assert np.isfinite(states_arr).all(), "states com valores não-finitos"

    # Readout
    final_state = states_arr[-1].reshape(1, -1)
    features_scaled = scaler.transform(final_state).reshape(-1)
    logits = (
        weight_output @ features_scaled.reshape(-1, 1) + bias_output.reshape(-1, 1)
    ).reshape(-1)
    prediction = int(np.argmax(logits))

    assert np.isfinite(features_scaled).all() and np.isfinite(logits).all()

    return {
        "shift": shift,
        "gray": gray.astype(np.uint16).tolist(),
        "binary": binary.astype(np.uint8).tolist(),
        "pulses": pulses_uint8.astype(np.uint8).tolist(),
        "states": states_arr.reshape(66, N).tolist(),
        "features_scaled": features_scaled.tolist(),
        "logits": logits.tolist(),
        "prediction": prediction,
    }
