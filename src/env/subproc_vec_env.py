import multiprocessing as mp
import os
import sys

_SRC_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _SRC_ROOT not in sys.path:
    sys.path.insert(0, _SRC_ROOT)


def _worker(remote, parent_remote, config):
    parent_remote.close()
    if config.get("headless"):
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

    from env.car_parking_base import CarParking
    from env.env_wrapper import CarParkingWrapper

    env = CarParkingWrapper(CarParking(**config["env_kwargs"]))
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "reset":
                if data is None:
                    obs = env.reset()
                else:
                    obs = env.reset(*data)
                remote.send(obs)
            elif cmd == "step":
                obs, reward, done, info = env.step(data)
                remote.send((obs, reward, done, info))
            elif cmd == "close":
                env.close()
                remote.close()
                break
            else:
                raise RuntimeError("Unknown command: %s" % cmd)
    except KeyboardInterrupt:
        pass


class SubprocVecEnv:
    def __init__(self, env_kwargs, num_envs, headless=True, start_method=None):
        self.num_envs = num_envs
        if start_method is None:
            start_method = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
        self.ctx = mp.get_context(start_method)
        self.remotes, self.work_remotes = zip(*[self.ctx.Pipe() for _ in range(num_envs)])
        self.ps = []
        config = {"env_kwargs": env_kwargs, "headless": headless}
        for work_remote, remote in zip(self.work_remotes, self.remotes):
            process = self.ctx.Process(
                target=_worker,
                args=(work_remote, remote, config),
                daemon=True,
            )
            process.start()
            work_remote.close()
            self.ps.append(process)

    def reset(self, reset_args_list=None):
        if reset_args_list is not None and len(reset_args_list) != self.num_envs:
            raise ValueError("reset_args_list length must match num_envs")
        for i, remote in enumerate(self.remotes):
            args = None if reset_args_list is None else reset_args_list[i]
            remote.send(("reset", args))
        return [remote.recv() for remote in self.remotes]

    def reset_at(self, index, *args):
        self.remotes[index].send(("reset", args))
        return self.remotes[index].recv()

    def step(self, actions):
        if len(actions) != self.num_envs:
            raise ValueError("actions length must match num_envs")
        for remote, action in zip(self.remotes, actions):
            remote.send(("step", action))
        results = [remote.recv() for remote in self.remotes]
        obs, rewards, dones, infos = zip(*results)
        return list(obs), list(rewards), list(dones), list(infos)

    def close(self):
        for remote in self.remotes:
            remote.send(("close", None))
        for process in self.ps:
            process.join()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
