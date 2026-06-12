from pathlib import Path
from mss import MSS
import numpy as np
import cv2
import json
import math
import time
from datetime import datetime


BASE_DIR = Path(__file__).parent
IMG_DIR = BASE_DIR / "img"

HUD_STATE_PATH = BASE_DIR / "hud_state.json"
MAP_STATE_PATH = BASE_DIR / "map_state.json"
MARKER_ROLES_PATH = BASE_DIR / "marker_roles.json"

LOOP_DELAY = 0.3
RUN_LOOP = True

MARKER_THRESHOLD = 0.95
PLAYER_THRESHOLD = 0.95

SAVE_MAP_CAPTURE = False

IGNORAR_TEMPLATES = {
    "map_top",
    "map_bottom_left",
    "map_bottom_right",
}


def agora_iso():
    return datetime.now().isoformat(timespec="seconds")


def carregar_json(path, default=None):
    if not path.exists():
        return default

    with open(path, "r", encoding="utf-8") as arquivo:
        return json.load(arquivo)


def salvar_json(path, dados):
    with open(path, "w", encoding="utf-8") as arquivo:
        json.dump(dados, arquivo, indent=4, ensure_ascii=False)


def carregar_template(path):
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)

    if img is None:
        raise FileNotFoundError(f"Não achei o template: {path}")

    if len(img.shape) == 2:
        bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        mask = None
        return bgr, mask

    if img.shape[2] == 4:
        bgr = img[:, :, :3]
        alpha = img[:, :, 3]
        mask = np.where(alpha > 10, 255, 0).astype(np.uint8)

        if cv2.countNonZero(mask) == 0:
            mask = None

        return bgr, mask

    return img, None


def listar_templates_mapa():
    templates = {}

    for path in IMG_DIR.glob("map_*.png"):
        nome = path.stem

        if nome in IGNORAR_TEMPLATES:
            continue

        bgr, mask = carregar_template(path)

        templates[nome] = {
            "name": nome,
            "path": str(path),
            "image": bgr,
            "mask": mask,
            "width": bgr.shape[1],
            "height": bgr.shape[0],
        }

    return templates


def criar_ou_atualizar_roles(templates):
    roles = carregar_json(MARKER_ROLES_PATH, default={})

    alterou = False

    for nome in templates:
        if nome == "map_player":
            continue

        if nome not in roles:
            roles[nome] = {
                "enabled": True,
                "action": "undefined",
                "priority": 100,
                "description": "Defina aqui: walk, stand, box_point, start_lure, end_lure, check, ignore etc."
            }
            alterou = True

    for nome in list(roles.keys()):
        if nome not in templates and nome != "map_player":
            roles[nome]["missing_template"] = True
            alterou = True

    if alterou or not MARKER_ROLES_PATH.exists():
        salvar_json(MARKER_ROLES_PATH, roles)

    return roles


def capturar_regiao(sct, regiao):
    img = np.array(sct.grab(regiao))
    frame = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return frame


def match_template(frame, template, threshold):
    tpl = template["image"]
    mask = template["mask"]

    if frame.shape[0] < tpl.shape[0] or frame.shape[1] < tpl.shape[1]:
        return []

    try:
        if mask is not None:
            resultado = cv2.matchTemplate(frame, tpl, cv2.TM_CCORR_NORMED, mask=mask)
        else:
            resultado = cv2.matchTemplate(frame, tpl, cv2.TM_CCOEFF_NORMED)
    except cv2.error:
        resultado = cv2.matchTemplate(frame, tpl, cv2.TM_CCOEFF_NORMED)

    resultado = np.nan_to_num(resultado, nan=0.0, posinf=0.0, neginf=0.0)

    ys, xs = np.where(resultado >= threshold)

    candidatos = []

    for x, y in zip(xs, ys):
        score = float(resultado[y, x])

        candidatos.append({
            "x": int(x),
            "y": int(y),
            "score": score,
        })

    candidatos.sort(key=lambda item: item["score"], reverse=True)

    return remover_matches_repetidos(
        candidatos,
        min_dist=max(5, min(template["width"], template["height"]) // 2)
    )


def remover_matches_repetidos(candidatos, min_dist=8):
    filtrados = []

    for candidato in candidatos:
        cx = candidato["x"]
        cy = candidato["y"]

        repetido = False

        for item in filtrados:
            if abs(cx - item["x"]) <= min_dist and abs(cy - item["y"]) <= min_dist:
                repetido = True
                break

        if not repetido:
            filtrados.append(candidato)

    return filtrados


def remover_conflitos_entre_templates(deteccoes, min_dist=8):
    deteccoes.sort(key=lambda item: item["score"], reverse=True)

    filtradas = []

    for det in deteccoes:
        x = det["rel"]["x"]
        y = det["rel"]["y"]

        conflito = False

        for item in filtradas:
            ix = item["rel"]["x"]
            iy = item["rel"]["y"]

            if abs(x - ix) <= min_dist and abs(y - iy) <= min_dist:
                conflito = True
                break

        if not conflito:
            filtradas.append(det)

    filtradas.sort(key=lambda item: item["priority"])

    return filtradas


def calcular_distancia_rel(marker, player):
    dx = marker["rel"]["x"] - player["rel"]["x"]
    dy = marker["rel"]["y"] - player["rel"]["y"]
    return math.hypot(dx, dy)


def escolher_proximo_alvo(markers, player, reach_threshold=20):
    if not markers:
        return None

    valid_markers = [
        marker for marker in markers
        if marker.get("action") != "ignore"
    ]

    if not valid_markers:
        return None

    for marker in valid_markers:
        marker["distance"] = calcular_distancia_rel(marker, player)
        marker["reached"] = marker["distance"] <= reach_threshold

    unreached = [marker for marker in valid_markers if not marker["reached"]]

    if unreached:
        return min(unreached, key=lambda marker: marker["distance"])

    return min(valid_markers, key=lambda marker: marker["distance"])


def detectar_player(frame_mapa, templates, map_content):
    if "map_player" not in templates:
        return {
            "found": False,
            "source": "assumed_center",
            "rel": {
                "x": map_content["width"] // 2,
                "y": map_content["height"] // 2,
            },
            "abs": {
                "x": map_content["left"] + map_content["width"] // 2,
                "y": map_content["top"] + map_content["height"] // 2,
            },
            "score": None,
        }

    template = templates["map_player"]
    matches = match_template(frame_mapa, template, PLAYER_THRESHOLD)

    if not matches:
        return {
            "found": False,
            "source": "assumed_center",
            "rel": {
                "x": map_content["width"] // 2,
                "y": map_content["height"] // 2,
            },
            "abs": {
                "x": map_content["left"] + map_content["width"] // 2,
                "y": map_content["top"] + map_content["height"] // 2,
            },
            "score": None,
        }

    melhor = matches[0]

    rel_x = melhor["x"] + template["width"] // 2
    rel_y = melhor["y"] + template["height"] // 2

    return {
        "found": True,
        "source": "template",
        "rel": {
            "x": int(rel_x),
            "y": int(rel_y),
        },
        "abs": {
            "x": int(map_content["left"] + rel_x),
            "y": int(map_content["top"] + rel_y),
        },
        "score": round(melhor["score"], 3),
    }


def detectar_marcadores(frame_mapa, templates, roles, map_content, player):
    deteccoes = []

    for nome, template in templates.items():
        if nome == "map_player":
            continue

        role = roles.get(nome, {})

        if not role.get("enabled", True):
            continue

        matches = match_template(frame_mapa, template, MARKER_THRESHOLD)

        for match in matches:
            rel_x = match["x"] + template["width"] // 2
            rel_y = match["y"] + template["height"] // 2

            abs_x = map_content["left"] + rel_x
            abs_y = map_content["top"] + rel_y

            dx = rel_x - player["rel"]["x"]
            dy = rel_y - player["rel"]["y"]

            distance = math.hypot(dx, dy)

            deteccoes.append({
                "template": nome,
                "action": role.get("action", "undefined"),
                "priority": int(role.get("priority", 100)),
                "score": round(match["score"], 3),
                "rel": {
                    "x": int(rel_x),
                    "y": int(rel_y),
                },
                "abs": {
                    "x": int(abs_x),
                    "y": int(abs_y),
                },
                "delta_from_player": {
                    "dx": int(dx),
                    "dy": int(dy),
                },
                "distance": round(distance, 3),
                "size": {
                    "width": template["width"],
                    "height": template["height"],
                }
            })

    return remover_conflitos_entre_templates(deteccoes, min_dist=8)


def ler_hud_state():
    hud = carregar_json(HUD_STATE_PATH)

    if not hud:
        raise FileNotFoundError(f"Não achei {HUD_STATE_PATH}. Rode o main.py primeiro.")

    if "map" not in hud:
        raise ValueError("hud_state.json não tem a chave 'map'.")

    if not hud["map"].get("found"):
        raise ValueError("Mapa não está detectado no hud_state.json.")

    return hud


def interpretar_mapa(sct, templates, roles):
    hud = ler_hud_state()
    map_content = hud["map"]["content"]

    frame_mapa = capturar_regiao(sct, map_content)

    if SAVE_MAP_CAPTURE:
        cv2.imwrite(str(BASE_DIR / "debug_map_content.png"), frame_mapa)

    player = detectar_player(frame_mapa, templates, map_content)

    markers = detectar_marcadores(
        frame_mapa,
        templates,
        roles,
        map_content,
        player
    )

    next_target = escolher_proximo_alvo(markers, player)

    estado = {
        "updated_at": agora_iso(),
        "map": {
            "content": map_content,
            "panel": hud["map"].get("panel"),
        },
        "player": player,
        "markers": markers,
        "total_markers": len(markers),
        "next_target": next_target,
    }

    return estado


def imprimir_estado_mapa(estado):
    print("Mapa interpretado:")
    print("  Player:", estado["player"])
    print("  Total de marcações:", estado["total_markers"])

    if estado.get("next_target"):
        alvo = estado["next_target"]
        print("  Próximo alvo:")
        print(f"    template={alvo['template']} | action={alvo['action']} | distance={alvo['distance']} | rel={alvo['rel']}")

    for marker in estado["markers"]:
        print(
            f"  - {marker['template']} | "
            f"action={marker['action']} | "
            f"score={marker['score']} | "
            f"rel={marker['rel']} | "
            f"abs={marker['abs']} | "
            f"delta={marker['delta_from_player']} | "
            f"distance={marker['distance']}"
        )

    print("-" * 80)


def main():
    templates = listar_templates_mapa()
    roles = criar_ou_atualizar_roles(templates)

    print("Templates carregados:")
    for nome in templates:
        print(" ", nome)

    print("-" * 80)

    with MSS() as sct:
        try:
            while True:
                estado = interpretar_mapa(sct, templates, roles)
                salvar_json(MAP_STATE_PATH, estado)
                imprimir_estado_mapa(estado)

                if not RUN_LOOP:
                    break

                time.sleep(LOOP_DELAY)

        except KeyboardInterrupt:
            print("map_reader encerrado pelo usuário.")


if __name__ == "__main__":
    main()