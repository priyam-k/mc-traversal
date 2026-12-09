import json
import socket

from stable_baselines3 import PPO

HOST, PORT = "127.0.0.1", 4242

# model = PPO.load("runs/...", device="cpu")

server = socket.create_server((HOST, PORT))
print(f"Listening on port {PORT}")

while True:
    conn, addr = server.accept()
    print("mod connected!")

    with conn, conn.makefile("rw", encoding="utf-8", newline="\n") as f:
        for line in f:
            # get state
            state = json.loads(line)
            print(state)
            # convert state to obs

            # convert obs to action
            # action, _ = model.predict(obs, deterministic=True)
            # convert action to real inputs

            # send actions
            reply = {
                "forward": True,
                "backward": False,
                "left": False,
                "right": False,
                "jump": False,
                "shift": True,
                "sprint": False
            }
            f.write(json.dumps(reply) + "\n")
            f.flush()

    print("mod disconnected")