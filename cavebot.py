import json
import math
import os
import sys
import time

try:
    import pyautogui
    pyautogui.FAILSAFE = True
except ImportError:
    pyautogui = None

MAP_STATE_PATH = os.path.join(os.path.dirname(__file__), "map_state.json")
POLL_INTERVAL = 0.4
ARRIVAL_THRESHOLD = 25
CLICK_DELAY = 0.2
TARGET_TIMEOUT = 90


def load_map_state(path):
    if not os.path.exists(path):
        return None

    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def select_walk_target(state):
    if not state:
        return None

    next_target = state.get("next_target")
    if next_target and next_target.get("action") == "walk":
        return next_target

    markers = [
        marker for marker in state.get("markers", [])
        if marker.get("action") == "walk"
    ]
    if not markers:
        return None

    unreached = [m for m in markers if not m.get("reached", False)]
    candidates = unreached if unreached else markers
    return min(candidates, key=lambda marker: marker.get("distance", float("inf")))


def distance_rel(marker, player):
    return math.hypot(
        marker["rel"]["x"] - player["rel"]["x"],
        marker["rel"]["y"] - player["rel"]["y"],
    )


def set_cursor_and_click(x, y):
    if pyautogui is not None:
        pyautogui.moveTo(x, y)
        pyautogui.click()
        return

    import ctypes

    ctypes.windll.user32.SetCursorPos(int(x), int(y))
    ctypes.windll.user32.mouse_event(2, 0, 0, 0, 0)
    time.sleep(0.03)
    ctypes.windll.user32.mouse_event(4, 0, 0, 0, 0)


def wait_for_player_approach(state_path, target, threshold, timeout):
    start = time.time()
    target_template = target.get("template")
    target_rel = target.get("rel", {})

    while True:
        if time.time() - start > timeout:
            return False

        state = load_map_state(state_path)
        if not state or not state.get("player"):
            time.sleep(POLL_INTERVAL)
            continue

        player = state["player"]
        if not player.get("found"):
            time.sleep(POLL_INTERVAL)
            continue

        closest = None
        for marker in state.get("markers", []):
            if marker.get("action") != "walk":
                continue
            if marker.get("template") != target_template:
                continue

            dx = marker["rel"]["x"] - target_rel.get("x", 0)
            dy = marker["rel"]["y"] - target_rel.get("y", 0)
            if abs(dx) <= 12 and abs(dy) <= 12:
                closest = marker
                break

        if closest is None:
            current_distance = distance_rel(target, player)
        else:
            current_distance = closest.get("distance", distance_rel(closest, player))

        if current_distance <= threshold:
            return True

        print(f"Aguardando aproximação: {current_distance:.1f}px do alvo...")
        time.sleep(POLL_INTERVAL)


def format_marker(marker):
    return (
        f"{marker.get('template')} action={marker.get('action')} "
        f"distance={marker.get('distance', 0):.1f} rel={marker.get('rel')} abs={marker.get('abs')}"
    )


def main():
    print("cavebot iniciado")
    print("Map state file:", MAP_STATE_PATH)

    if not os.path.exists(MAP_STATE_PATH):
        print("Erro: map_state.json não existe. Rode main.py / map_reader.py antes.")
        sys.exit(1)

    while True:
        state = load_map_state(MAP_STATE_PATH)
        if not state:
            print("map_state.json inválido ou vazio, aguardando...")
            time.sleep(POLL_INTERVAL)
            continue

        target = select_walk_target(state)
        if target is None:
            print("Nenhum marcador walk encontrado. Aguardando atualização...")
            time.sleep(POLL_INTERVAL * 5)
            continue

        if target.get("distance", float("inf")) <= ARRIVAL_THRESHOLD:
            print("Alvo já muito próximo, selecionando próximo marcador...")
            time.sleep(POLL_INTERVAL)
            continue

        abs_pos = target.get("abs") or {}
        x = abs_pos.get("x")
        y = abs_pos.get("y")
        if x is None or y is None:
            print("Alvo inválido sem coordenadas absolutas. Aguardando...")
            time.sleep(POLL_INTERVAL)
            continue

        print("Clicando no destino:", format_marker(target))
        set_cursor_and_click(x, y)
        time.sleep(CLICK_DELAY)

        arrived = wait_for_player_approach(MAP_STATE_PATH, target, ARRIVAL_THRESHOLD, TARGET_TIMEOUT)
        if arrived:
            print("Player chegou ao marcador.")
        else:
            print("Tempo limite atingido sem aproximação. Procurando novo alvo...")

        time.sleep(1)


if __name__ == "__main__":
    main()
