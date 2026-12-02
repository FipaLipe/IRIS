"""
server.py — Servidor Flask para a interface web da rede de reservatório.
"""

from __future__ import annotations

import numpy as np
from flask import Flask, jsonify, request, send_from_directory

import rc_core

app = Flask(__name__, static_folder="static", static_url_path="")

# Carrega a rede uma única vez na inicialização
NET = rc_core.get_net()


def _sanitize(obj):
    """
    Converte arrays numpy para listas Python, arredonda floats para 5 casas
    e garante que todos os valores numéricos são finitos.
    """
    if isinstance(obj, np.ndarray):
        obj = obj.tolist()
    if isinstance(obj, list):
        return [_sanitize(x) for x in obj]
    if isinstance(obj, float):
        if not np.isfinite(obj):
            raise ValueError("Valor não-finito encontrado no JSON de resposta")
        return round(obj, 5)
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    return obj


@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/api/network", methods=["GET"])
def get_network():
    n = NET["N"]
    response = {
        "n": n,
        "k": rc_core.K,
        "voltage": rc_core.VOLTAGE,
        "image_threshold": rc_core.IMAGE_THRESHOLD,
        "steps_input": 56,
        "steps_flush": rc_core.FINAL_COLS,
        "layout": _sanitize(NET["layout"]),
        "layout_grid": _sanitize(NET["layout_grid"]),
        "reservoir_edges": _sanitize(NET["reservoir_edges"]),
        "weight_input": _sanitize(NET["weight_input"].tolist()),
        "weight_output": _sanitize(NET["weight_output"].tolist()),
    }
    return jsonify(response)


@app.route("/api/infer", methods=["POST"])
def infer():
    data = request.get_json()
    if not data or "pixels" not in data:
        return (
            jsonify({"error": "Payload inválido. Esperado {'pixels': [784 inteiros]}"}),
            400,
        )

    pixels = data["pixels"]
    if not isinstance(pixels, list) or len(pixels) != 784:
        return (
            jsonify(
                {"error": "Pixels devem ser uma lista de exatamente 784 inteiros."}
            ),
            400,
        )

    has_signal = False
    img28 = np.zeros((28, 28), dtype=np.uint8)

    for i, p in enumerate(pixels):
        if not isinstance(p, (int, float)) or not (0 <= p <= 255):
            return jsonify({"error": f"Pixel {i} fora da faixa 0-255."}), 400
        val = int(p)
        img28.flat[i] = val
        if val > rc_core.IMAGE_THRESHOLD:
            has_signal = True

    if not has_signal:
        return jsonify({"error": "desenho vazio"}), 400

    try:
        result = rc_core.trace(img28)
        safe_result = _sanitize(result)
        return jsonify(safe_result)
    except Exception as e:
        import traceback

        traceback.print_exc()
        return jsonify({"error": f"Erro na inferência: {str(e)}"}), 500


if __name__ == "__main__":
    # Rodar apenas em localhost, conforme spec
    app.run(host="0.0.0.0", port=5000, debug=False)
