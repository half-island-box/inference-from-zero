"""``python -m minisgl --model ...``：启动 OpenAI 兼容服务或交互式 shell。"""

from minisgl.server import launch_server

if __name__ == "__main__":
    launch_server()
