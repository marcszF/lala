from mss import MSS
import numpy as np
import cv2
import time


TOP_TEMPLATE_PATH = "./img/battle_top.png"
BOTTOM_TEMPLATE_PATH = "./img/battle_bottom.png"
MAP_TOP_TEMPLATE_PATH = "./img/map_top.png"
MAP_BOTTOM_LEFT_TEMPLATE_PATH = "./img/map_bottom_left.png"
MAP_BOTTOM_RIGHT_TEMPLATE_PATH = "./img/map_bottom_right.png"

TOP_THRESHOLD = 0.88
BOTTOM_THRESHOLD = 0.82
MAP_TOP_THRESHOLD = 0.88
MAP_BOTTOM_LEFT_THRESHOLD = 0.82
MAP_BOTTOM_RIGHT_THRESHOLD = 0.82

MAX_BATTLE_WIDTH = 500
MAX_BATTLE_HEIGHT = 1000
MAX_MAP_WIDTH = 900
MAX_MAP_HEIGHT = 600

PANEL_LEFT_OFFSET = -3
PANEL_TOP_OFFSET = -2
PANEL_RIGHT_EXTRA = 3
PANEL_BOTTOM_EXTRA = 0

# Se True, para o script depois que achar o Battle uma vez.
# Se False, continua detectando em loop.
STOP_AFTER_FOUND = False

# Tempo entre cada verificação.
LOOP_DELAY = 0.3


def carregar_imagem_bgr(path):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)

    if img is None:
        raise FileNotFoundError(f"Não achei o arquivo: {path}")

    if len(img.shape) == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

    return img


def para_gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def capturar_tela(sct):
    monitor = sct.monitors[0]
    img = np.array(sct.grab(monitor))
    frame = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

    offset_x = monitor["left"]
    offset_y = monitor["top"]

    return frame, offset_x, offset_y


def buscar_melhores_matches(tela_gray, template_gray, threshold=0.85, max_resultados=10):
    resultado = cv2.matchTemplate(tela_gray, template_gray, cv2.TM_CCOEFF_NORMED)

    ys, xs = np.where(resultado >= threshold)

    candidatos = []

    for x, y in zip(xs, ys):
        score = resultado[y, x]
        candidatos.append((int(x), int(y), float(score)))

    candidatos.sort(key=lambda item: item[2], reverse=True)

    filtrados = []

    for x, y, score in candidatos:
        muito_perto = False

        for fx, fy, _ in filtrados:
            if abs(x - fx) < 20 and abs(y - fy) < 20:
                muito_perto = True
                break

        if not muito_perto:
            filtrados.append((x, y, score))

        if len(filtrados) >= max_resultados:
            break

    return filtrados


def buscar_melhor_match(tela_gray, template_gray):
    resultado = cv2.matchTemplate(tela_gray, template_gray, cv2.TM_CCOEFF_NORMED)

    _, max_val, _, max_loc = cv2.minMaxLoc(resultado)

    x, y = max_loc
    return int(x), int(y), float(max_val)


def detectar_battle(frame, offset_x, offset_y, top_template, bottom_template):
    tela_gray = para_gray(frame)

    top_anchor = top_template[:, :95]
    top_anchor_gray = para_gray(top_anchor)

    bottom_anchor = bottom_template[:, -20:]
    bottom_anchor_gray = para_gray(bottom_anchor)

    top_matches = buscar_melhores_matches(
        tela_gray,
        top_anchor_gray,
        threshold=TOP_THRESHOLD,
        max_resultados=10
    )

    if not top_matches:
        return None

    tela_h, tela_w = tela_gray.shape[:2]
    bottom_h, bottom_w = bottom_anchor_gray.shape[:2]

    for top_x, top_y, top_score in top_matches:
        roi_left = max(0, top_x + 80)
        roi_top = max(0, top_y + 20)
        roi_right = min(tela_w, top_x + MAX_BATTLE_WIDTH)
        roi_bottom = min(tela_h, top_y + MAX_BATTLE_HEIGHT)

        if roi_right <= roi_left or roi_bottom <= roi_top:
            continue

        roi = tela_gray[roi_top:roi_bottom, roi_left:roi_right]

        bottom_x_local, bottom_y_local, bottom_score = buscar_melhor_match(
            roi,
            bottom_anchor_gray
        )

        if bottom_score < BOTTOM_THRESHOLD:
            continue

        bottom_x = roi_left + bottom_x_local
        bottom_y = roi_top + bottom_y_local

        panel_left = top_x + PANEL_LEFT_OFFSET
        panel_top = top_y + PANEL_TOP_OFFSET
        panel_right = bottom_x + bottom_w + PANEL_RIGHT_EXTRA
        panel_bottom = bottom_y + bottom_h + PANEL_BOTTOM_EXTRA

        panel_width = panel_right - panel_left
        panel_height = panel_bottom - panel_top

        if panel_width < 120 or panel_height < 80:
            continue

        battle_panel = {
            "left": offset_x + panel_left,
            "top": offset_y + panel_top,
            "width": panel_width,
            "height": panel_height,
        }

        battle_content = {
            "left": battle_panel["left"] + 4,
            "top": battle_panel["top"] + 18,
            "width": battle_panel["width"] - 10,
            "height": battle_panel["height"] - 22,
        }

        return {
            "panel": battle_panel,
            "content": battle_content,
            "top_score": top_score,
            "bottom_score": bottom_score,
        }

    return None


def detectar_battle_em_regiao(frame, offset_x, offset_y, top_template, bottom_template, last_regiao, margem=40):
    tela_gray = para_gray(frame)
    battle_panel = last_regiao["panel"]
    tela_h, tela_w = tela_gray.shape[:2]

    roi_left = max(0, battle_panel["left"] - margem - offset_x)
    roi_top = max(0, battle_panel["top"] - margem - offset_y)
    roi_right = min(tela_w, battle_panel["left"] + battle_panel["width"] + margem - offset_x)
    roi_bottom = min(tela_h, battle_panel["top"] + battle_panel["height"] + margem - offset_y)

    if roi_right <= roi_left or roi_bottom <= roi_top:
        return None

    roi = tela_gray[roi_top:roi_bottom, roi_left:roi_right]
    top_anchor = top_template[:, :95]
    top_anchor_gray = para_gray(top_anchor)
    bottom_anchor = bottom_template[:, -20:]
    bottom_anchor_gray = para_gray(bottom_anchor)

    top_matches = buscar_melhores_matches(
        roi,
        top_anchor_gray,
        threshold=TOP_THRESHOLD,
        max_resultados=5
    )

    if not top_matches:
        return None

    bottom_h, bottom_w = bottom_anchor_gray.shape[:2]

    for top_x, top_y, top_score in top_matches:
        roi_left_inner = max(0, top_x + 80)
        roi_top_inner = max(0, top_y + 20)
        roi_right_inner = min(roi.shape[1], top_x + MAX_BATTLE_WIDTH)
        roi_bottom_inner = min(roi.shape[0], top_y + MAX_BATTLE_HEIGHT)

        if roi_right_inner <= roi_left_inner or roi_bottom_inner <= roi_top_inner:
            continue

        roi_inner = roi[roi_top_inner:roi_bottom_inner, roi_left_inner:roi_right_inner]
        bottom_x_local, bottom_y_local, bottom_score = buscar_melhor_match(
            roi_inner,
            bottom_anchor_gray
        )

        if bottom_score < BOTTOM_THRESHOLD:
            continue

        bottom_x = roi_left_inner + bottom_x_local
        bottom_y = roi_top_inner + bottom_y_local

        panel_left = top_x + PANEL_LEFT_OFFSET
        panel_top = top_y + PANEL_TOP_OFFSET
        panel_right = bottom_x + bottom_w + PANEL_RIGHT_EXTRA
        panel_bottom = bottom_y + bottom_h + PANEL_BOTTOM_EXTRA

        panel_width = panel_right - panel_left
        panel_height = panel_bottom - panel_top

        if panel_width < 120 or panel_height < 80:
            continue

        battle_panel = {
            "left": offset_x + panel_left,
            "top": offset_y + panel_top,
            "width": panel_width,
            "height": panel_height,
        }

        battle_content = {
            "left": battle_panel["left"] + 4,
            "top": battle_panel["top"] + 18,
            "width": battle_panel["width"] - 10,
            "height": battle_panel["height"] - 22,
        }

        return {
            "panel": battle_panel,
            "content": battle_content,
            "top_score": top_score,
            "bottom_score": bottom_score,
        }

    return None


def detectar_map(frame, offset_x, offset_y, top_template, bottom_left_template, bottom_right_template):
    tela_gray = para_gray(frame)

    top_anchor_gray = para_gray(top_template)
    top_matches = buscar_melhores_matches(
        tela_gray,
        top_anchor_gray,
        threshold=MAP_TOP_THRESHOLD,
        max_resultados=10
    )

    if not top_matches:
        return None

    tela_h, tela_w = tela_gray.shape[:2]
    bottom_left_gray = para_gray(bottom_left_template)
    bottom_right_gray = para_gray(bottom_right_template)
    bottom_left_h, bottom_left_w = bottom_left_gray.shape[:2]
    bottom_right_h, bottom_right_w = bottom_right_gray.shape[:2]

    for top_x, top_y, top_score in top_matches:
        roi_left = max(0, top_x - 40)
        roi_top = max(0, top_y)
        roi_right = min(tela_w, top_x + top_template.shape[1] + 40)
        roi_bottom = min(tela_h, top_y + MAX_MAP_HEIGHT)

        if roi_right <= roi_left or roi_bottom <= roi_top:
            continue

        roi = tela_gray[roi_top:roi_bottom, roi_left:roi_right]

        bottom_left_x_local, bottom_left_y_local, bottom_left_score = buscar_melhor_match(
            roi,
            bottom_left_gray
        )
        bottom_right_x_local, bottom_right_y_local, bottom_right_score = buscar_melhor_match(
            roi,
            bottom_right_gray
        )

        if bottom_left_score < MAP_BOTTOM_LEFT_THRESHOLD or bottom_right_score < MAP_BOTTOM_RIGHT_THRESHOLD:
            continue

        bottom_left_x = roi_left + bottom_left_x_local
        bottom_left_y = roi_top + bottom_left_y_local
        bottom_right_x = roi_left + bottom_right_x_local
        bottom_right_y = roi_top + bottom_right_y_local

        if bottom_left_y < top_y or bottom_right_y < top_y:
            continue

        if bottom_right_x <= bottom_left_x + 80:
            continue

        if abs(bottom_left_y - bottom_right_y) > 40:
            continue

        panel_left = top_x
        panel_top = top_y
        panel_right = max(bottom_right_x + bottom_right_w, top_x + top_template.shape[1])
        panel_bottom = max(bottom_left_y + bottom_left_h, bottom_right_y + bottom_right_h)

        panel_width = panel_right - panel_left
        panel_height = panel_bottom - panel_top

        if panel_width < 120 or panel_height < 80:
            continue

        map_panel = {
            "left": offset_x + panel_left,
            "top": offset_y + panel_top,
            "width": panel_width,
            "height": panel_height,
        }

        map_content = {
            "left": map_panel["left"] + 4,
            "top": map_panel["top"] + 18,
            "width": map_panel["width"] - 10,
            "height": map_panel["height"] - 22,
        }

        return {
            "panel": map_panel,
            "content": map_content,
            "top_score": top_score,
            "bottom_left_score": bottom_left_score,
            "bottom_right_score": bottom_right_score,
        }

    return None


def detectar_map_em_regiao(frame, offset_x, offset_y, top_template, bottom_left_template, bottom_right_template, last_regiao, margem=40):
    tela_gray = para_gray(frame)
    map_panel = last_regiao["panel"]
    tela_h, tela_w = tela_gray.shape[:2]

    roi_left = max(0, map_panel["left"] - margem - offset_x)
    roi_top = max(0, map_panel["top"] - margem - offset_y)
    roi_right = min(tela_w, map_panel["left"] + map_panel["width"] + margem - offset_x)
    roi_bottom = min(tela_h, map_panel["top"] + map_panel["height"] + margem - offset_y)

    if roi_right <= roi_left or roi_bottom <= roi_top:
        return None

    roi = tela_gray[roi_top:roi_bottom, roi_left:roi_right]
    top_anchor_gray = para_gray(top_template)
    bottom_left_gray = para_gray(bottom_left_template)
    bottom_right_gray = para_gray(bottom_right_template)

    top_matches = buscar_melhores_matches(
        roi,
        top_anchor_gray,
        threshold=MAP_TOP_THRESHOLD,
        max_resultados=5
    )

    if not top_matches:
        return None

    bottom_left_h, bottom_left_w = bottom_left_gray.shape[:2]
    bottom_right_h, bottom_right_w = bottom_right_gray.shape[:2]

    for top_x, top_y, top_score in top_matches:
        roi_left_inner = max(0, top_x - 40)
        roi_top_inner = max(0, top_y)
        roi_right_inner = min(roi.shape[1], top_x + top_template.shape[1] + 40)
        roi_bottom_inner = min(roi.shape[0], top_y + MAX_MAP_HEIGHT)

        if roi_right_inner <= roi_left_inner or roi_bottom_inner <= roi_top_inner:
            continue

        roi_inner = roi[roi_top_inner:roi_bottom_inner, roi_left_inner:roi_right_inner]

        bottom_left_x_local, bottom_left_y_local, bottom_left_score = buscar_melhor_match(
            roi_inner,
            bottom_left_gray
        )
        bottom_right_x_local, bottom_right_y_local, bottom_right_score = buscar_melhor_match(
            roi_inner,
            bottom_right_gray
        )

        if bottom_left_score < MAP_BOTTOM_LEFT_THRESHOLD or bottom_right_score < MAP_BOTTOM_RIGHT_THRESHOLD:
            continue

        bottom_left_x = roi_left + roi_left_inner + bottom_left_x_local
        bottom_left_y = roi_top + roi_top_inner + bottom_left_y_local
        bottom_right_x = roi_left + roi_left_inner + bottom_right_x_local
        bottom_right_y = roi_top + roi_top_inner + bottom_right_y_local

        if bottom_left_y < top_y or bottom_right_y < top_y:
            continue

        if bottom_right_x <= bottom_left_x + 80:
            continue

        if abs(bottom_left_y - bottom_right_y) > 40:
            continue

        top_abs_x = roi_left + top_x
        top_abs_y = roi_top + top_y

        panel_left = top_abs_x
        panel_top = top_abs_y
        panel_right = max(bottom_right_x + bottom_right_w, top_abs_x + top_template.shape[1])
        panel_bottom = max(bottom_left_y + bottom_left_h, bottom_right_y + bottom_right_h)

        panel_width = panel_right - panel_left
        panel_height = panel_bottom - panel_top

        if panel_width < 120 or panel_height < 80:
            continue

        map_panel = {
            "left": offset_x + panel_left,
            "top": offset_y + panel_top,
            "width": panel_width,
            "height": panel_height,
        }

        map_content = {
            "left": map_panel["left"] + 4,
            "top": map_panel["top"] + 18,
            "width": map_panel["width"] - 10,
            "height": map_panel["height"] - 22,
        }

        return {
            "panel": map_panel,
            "content": map_content,
            "top_score": top_score,
            "bottom_left_score": bottom_left_score,
            "bottom_right_score": bottom_right_score,
        }

    return None


def imprimir_regiao(regiao):
    print("Score topo:", round(regiao["top_score"], 3))
    print("Score fim:", round(regiao["bottom_score"], 3))
    print("Battle detectado:")
    print("Painel:", regiao["panel"])
    print("Conteúdo:", regiao["content"])
    print("-" * 60)


def main():
    top_template = carregar_imagem_bgr(TOP_TEMPLATE_PATH)
    bottom_template = carregar_imagem_bgr(BOTTOM_TEMPLATE_PATH)

    with MSS() as sct:
        try:
            while True:
                frame, offset_x, offset_y = capturar_tela(sct)

                regiao = detectar_battle(
                    frame,
                    offset_x,
                    offset_y,
                    top_template,
                    bottom_template
                )

                if regiao:
                    imprimir_regiao(regiao)

                    if STOP_AFTER_FOUND:
                        break
                else:
                    print("Battle não encontrado.")

                time.sleep(LOOP_DELAY)

        except KeyboardInterrupt:
            print("Script encerrado pelo usuário.")


if __name__ == "__main__":
    main()