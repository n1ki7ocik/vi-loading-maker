"""Interactive console wizard launched by start.bat."""

import glob
import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from scripts.render import normalize_screen_list, run_pipeline


def find_audio_files(audio_dir: str):
    exts = ("*.mp3", "*.wav", "*.m4a", "*.ogg", "*.flac")
    files = []
    for ext in exts:
        files.extend(glob.glob(os.path.join(audio_dir, ext)))
    return sorted(files)


def main() -> None:
    print("==============================================")
    print("        VI LOADING SCREEN MAKER (1:1)         ")
    print("==============================================\n")

    assets_dir = os.path.join(ROOT_DIR, "assets")
    custom_dir = os.path.join(ROOT_DIR, "custom")
    output_dir = os.path.join(ROOT_DIR, "output")
    audio_dir = os.path.join(assets_dir, "audio")

    # 1. Screens selection
    print("1) Какие экраны рендерить?")
    print("   Enter — автоматически все, для которых найдены PNG в папке custom/")
    print("   Или введи номера через запятую в нужном порядке, например: 02,04,07,11,12,14")
    raw_screens = input("   > ").strip()
    screens = normalize_screen_list(raw_screens) if raw_screens else None

    # 2. Music selection
    audio_files = find_audio_files(audio_dir)
    music = None
    print("\n2) Музыка (подшивается с 0:00 до конца ролика с плавным fade-out):")
    if not audio_files:
        print("   В assets/audio/ треков нет — рендерим без звука.")
    else:
        print("   0) Без музыки")
        for idx, path in enumerate(audio_files, 1):
            print(f"   {idx}) {os.path.basename(path)}")
        default_choice = "1"
        choice = input(f"   Выбери номер [по умолчанию {default_choice}]: ").strip() or default_choice
        if choice.isdigit():
            c = int(choice)
            if 1 <= c <= len(audio_files):
                music = audio_files[c - 1]

    # 3. Export preset
    print("\n3) Пресет экспорта:")
    print("   1) Master (2560x1440, максимальное качество) [по умолчанию]")
    print("   2) Discord (2560x1440, до 20 МБ)")
    print("   3) Оба сразу")
    p_choice = input("   > ").strip() or "1"
    preset_map = {"1": "master", "2": "discord", "3": "both"}
    preset = preset_map.get(p_choice, "master")

    print("\nПогнали рендерить...\n")
    run_pipeline(
        screens=screens,
        preset=preset,
        music=music,
        assets_dir=assets_dir,
        custom_dir=custom_dir,
        output_dir=output_dir,
    )
    print("\nГотово! Все файлы лежат в папке output\\")


if __name__ == "__main__":
    main()
