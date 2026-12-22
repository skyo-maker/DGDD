"""Entry point: python -m rally3d serve | analyze | export | check-gpu."""
import argparse
import os
from pathlib import Path
import sys
from threading import Timer
import webbrowser

from .runtime import DEFAULT_STORE, use_local_runtime


def main():
    parser = argparse.ArgumentParser(description="弧线 · 单目乒乓球三维回放")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check-gpu", help="运行四个模型并检查实际 CUDA 计算节点")
    serve = commands.add_parser("serve", help="启动本地回放工作台")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--open", action="store_true", help="同时在浏览器打开")
    analyze = commands.add_parser("analyze", help="从比赛视频生成新回放")
    analyze.add_argument("video", help="本机视频路径或项目视频编号，例如 v000038")
    analyze.add_argument("--title")
    analyze.add_argument("--id", help="指定新回放编号")
    analyze.add_argument("--annotations", type=Path, help="显式以项目二维框标注作为输入")
    analyze.add_argument("--no-players", action="store_true", help="仅处理球台和球")
    analyze.add_argument("--corners", type=float, nargs=8, help="近左、近右、远右、远左的原图坐标")
    analyze.add_argument("--corner-frame", type=int, default=0)
    export = commands.add_parser("export", help="将已完成回放导出为版本化 JSON")
    export.add_argument("id")
    export.add_argument("output", type=Path)
    for cmd in (serve, analyze, export):
        cmd.add_argument("--store", type=Path, default=DEFAULT_STORE)
    for cmd in (serve, analyze):
        cmd.add_argument("--device", choices=("auto", "cuda", "cpu"), help="推理设备，默认自动选择")
    args = parser.parse_args()
    if getattr(args, "device", None):
        os.environ["RALLY3D_DEVICE"] = args.device
    if args.command == "check-gpu":
        os.environ["RALLY3D_DEVICE"] = "auto"
    use_local_runtime()
    if args.command == "check-gpu":
        from .inference import check_gpu
        check_gpu()
        return
    if args.command in ("serve", "analyze"):
        from .inference import backend
        provider, detail = backend()
        print(f"模型推理首选 {provider} · {detail}", flush=True)
    if args.command == "serve":
        from .service import make_server
        server = make_server(args.store, args.port)
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"弧线工作台 {url}  按 Ctrl+C 退出", flush=True)
        if args.open:
            Timer(.4, lambda: webbrowser.open(url)).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            server.app.worker.shutdown(cancel_futures=True)
        return
    from .library import Library, as_json
    library = Library(args.store)
    if args.command == "export":
        text = as_json(library.load(args.id)["replay"])
        with args.output.open("x", encoding="utf-8") as file:
            file.write(text)
        print(args.output)
        return
    from .pipeline import apply_edits, extract, solve
    from .video import catalog
    path, title = catalog().get(args.video, (Path(args.video), Path(args.video).stem))
    def progress(fraction, message):
        print(f"{fraction:5.0%}  {message}", flush=True)
    state = extract(path, args.annotations, not args.no_players, progress)
    if args.corners:
        corners = list(zip(args.corners[::2], args.corners[1::2]))
        apply_edits(state, corners, args.corner_frame)
    replay = solve(state, args.title or title, progress)
    key = library.save(state, replay, key=args.id)
    print(f"回放 {key} 已保存到 {args.store}。", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError, KeyError) as error:
        sys.exit(str(error))
