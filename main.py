from mss import MSS
import json
import time
from datetime import datetime

from detecthud import (
    TOP_TEMPLATE_PATH,
    BOTTOM_TEMPLATE_PATH,
    MAP_TOP_TEMPLATE_PATH,
    MAP_BOTTOM_LEFT_TEMPLATE_PATH,
    MAP_BOTTOM_RIGHT_TEMPLATE_PATH,
    carregar_imagem_bgr,
    capturar_tela,
    detectar_battle,
    detectar_battle_em_regiao,
    detectar_map,
    detectar_map_em_regiao,
)

from map_reader import (
    listar_templates_mapa,
    criar_ou_atualizar_roles,
    interpretar_mapa,
)

import threading
import sys
import cavebot

HUD_STATE_PATH = "hud_state.json"
MAP_STATE_PATH = "map_state.json"

LOOP_DELAY = 0.5
TRACKED_LOOP_DELAY = 1.5
SALVAR_APENAS_QUANDO_MUDAR = True


def agora_iso():
    return datetime.now().isoformat(timespec="seconds")


def salvar_json(path, dados):
    with open(path, "w", encoding="utf-8") as arquivo:
        json.dump(dados, arquivo, indent=4, ensure_ascii=False)


def salvar_hud_state(dados):
    salvar_json(HUD_STATE_PATH, dados)


def montar_hud_state(regiao_battle, regiao_map):
    battle = {
        "found": bool(regiao_battle),
        "panel": regiao_battle["panel"] if regiao_battle else None,
        "content": regiao_battle["content"] if regiao_battle else None,
        "top_score": round(regiao_battle["top_score"], 3) if regiao_battle else None,
        "bottom_score": round(regiao_battle["bottom_score"], 3) if regiao_battle else None,
    }

    map_state = {
        "found": bool(regiao_map),
        "panel": regiao_map["panel"] if regiao_map else None,
        "content": regiao_map["content"] if regiao_map else None,
        "top_score": round(regiao_map["top_score"], 3) if regiao_map else None,
        "bottom_left_score": round(regiao_map["bottom_left_score"], 3) if regiao_map else None,
        "bottom_right_score": round(regiao_map["bottom_right_score"], 3) if regiao_map else None,
    }

    return {
        "updated_at": agora_iso(),
        "battle": battle,
        "map": map_state,
    }


def montar_hud_nao_encontrado():
    return montar_hud_state(None, None)


def hud_mudou(estado_antigo, estado_novo):
    if estado_antigo is None:
        return True

    return (
        estado_antigo.get("battle") != estado_novo.get("battle")
        or estado_antigo.get("map") != estado_novo.get("map")
    )


def imprimir_estado(estado):
    battle = estado["battle"]
    mapa = estado["map"]

    if battle["found"]:
        print("Battle detectado:")
        print("  Score topo:", battle["top_score"])
        print("  Score fim:", battle["bottom_score"])
        print("  Painel:", battle["panel"])
        print("  Conteúdo:", battle["content"])
    else:
        print("Battle não encontrado.")

    if mapa["found"]:
        print("Mapa detectado:")
        print("  Score topo:", mapa["top_score"])
        print("  Score bottom left:", mapa["bottom_left_score"])
        print("  Score bottom right:", mapa["bottom_right_score"])
        print("  Painel:", mapa["panel"])
        print("  Conteúdo:", mapa["content"])
    else:
        print("Mapa não encontrado.")

    print("-" * 60)


def main():
    top_template = carregar_imagem_bgr(TOP_TEMPLATE_PATH)
    bottom_template = carregar_imagem_bgr(BOTTOM_TEMPLATE_PATH)
    map_top_template = carregar_imagem_bgr(MAP_TOP_TEMPLATE_PATH)
    map_bottom_left_template = carregar_imagem_bgr(MAP_BOTTOM_LEFT_TEMPLATE_PATH)
    map_bottom_right_template = carregar_imagem_bgr(MAP_BOTTOM_RIGHT_TEMPLATE_PATH)

    marker_templates = listar_templates_mapa()
    marker_roles = criar_ou_atualizar_roles(marker_templates)
    # inicia cavebot em thread se passado --cavebot
    if '--cavebot' in sys.argv:
        t = threading.Thread(target=cavebot.main, daemon=True)
        t.start()
        print("cavebot thread started")

    ultimo_estado_salvo = None
    ultimo_regiao_battle = None
    ultimo_regiao_map = None

    with MSS() as sct:
        try:
            while True:
                frame, offset_x, offset_y = capturar_tela(sct)

                if ultimo_regiao_battle is not None:
                    regiao_battle = detectar_battle_em_regiao(
                        frame,
                        offset_x,
                        offset_y,
                        top_template,
                        bottom_template,
                        ultimo_regiao_battle,
                    )
                    if regiao_battle is None:
                        regiao_battle = detectar_battle(
                            frame,
                            offset_x,
                            offset_y,
                            top_template,
                            bottom_template,
                        )
                else:
                    regiao_battle = detectar_battle(
                        frame,
                        offset_x,
                        offset_y,
                        top_template,
                        bottom_template,
                    )

                if ultimo_regiao_map is not None:
                    regiao_map = detectar_map_em_regiao(
                        frame,
                        offset_x,
                        offset_y,
                        map_top_template,
                        map_bottom_left_template,
                        map_bottom_right_template,
                        ultimo_regiao_map,
                    )
                    if regiao_map is None:
                        regiao_map = detectar_map(
                            frame,
                            offset_x,
                            offset_y,
                            map_top_template,
                            map_bottom_left_template,
                            map_bottom_right_template,
                        )
                else:
                    regiao_map = detectar_map(
                        frame,
                        offset_x,
                        offset_y,
                        map_top_template,
                        map_bottom_left_template,
                        map_bottom_right_template,
                    )

                if regiao_battle:
                    ultimo_regiao_battle = regiao_battle
                else:
                    ultimo_regiao_battle = None

                if regiao_map:
                    ultimo_regiao_map = regiao_map
                else:
                    ultimo_regiao_map = None

                estado_atual = montar_hud_state(regiao_battle, regiao_map)

                if not SALVAR_APENAS_QUANDO_MUDAR or hud_mudou(ultimo_estado_salvo, estado_atual):
                    salvar_hud_state(estado_atual)
                    imprimir_estado(estado_atual)
                    ultimo_estado_salvo = estado_atual

                    if estado_atual["map"]["found"]:
                        estado_mapa = interpretar_mapa(
                            sct,
                            marker_templates,
                            marker_roles,
                        )

                        salvar_json(MAP_STATE_PATH, estado_mapa)

                        print("Mapa interpretado:")
                        print("  Player:", estado_mapa["player"])
                        print("  Total de marcações:", estado_mapa["total_markers"])

                        for marker in estado_mapa["markers"]:
                            print(
                                f"  - {marker['template']} | "
                                f"action={marker['action']} | "
                                f"score={marker['score']} | "
                                f"rel={marker['rel']} | "
                                f"abs={marker['abs']} | "
                                f"delta={marker['delta_from_player']}"
                            )

                        if estado_mapa.get("next_target"):
                            alvo = estado_mapa["next_target"]
                            print("Próximo marcador escolhido:")
                            print(
                                f"  template={alvo['template']} | "
                                f"action={alvo['action']} | "
                                f"distance={alvo['distance']} | "
                                f"rel={alvo['rel']}"
                            )

                        print("-" * 60)
                    else:
                        print("Mapa não encontrado. Não foi possível interpretar marcações.")

                if ultimo_regiao_battle is not None or ultimo_regiao_map is not None:
                    time.sleep(TRACKED_LOOP_DELAY)
                else:
                    time.sleep(LOOP_DELAY)

        except KeyboardInterrupt:
            print("Main encerrado pelo usuário.")


if __name__ == "__main__":
    main()