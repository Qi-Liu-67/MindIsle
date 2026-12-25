"""MindIsle 应用入口（Flask + HTML/CSS/JS，无前端框架）。

启动：
  python app.py                     # http://127.0.0.1:5000
  python app.py --port 8000
  python app.py --seed-demo         # 先写入几条演示记录
"""

from __future__ import annotations

import argparse

from mindisle import create_app

app = create_app()


def main() -> None:
    parser = argparse.ArgumentParser(description="MindIsle 本地服务")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--seed-demo", action="store_true", help="为演示账号写入几条示例记录")
    args = parser.parse_args()

    if args.seed_demo:
        from mindisle.demo import seed_demo

        seed_demo()

    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
