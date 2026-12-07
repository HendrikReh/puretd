"""Own a GNUbg child on macOS, where Linux's parent-death signal is unavailable."""
from contextlib import closing
import os
import select
import subprocess
import sys


class MacGnubgProcess:
    """Expose the engine PID while its supervisor handles termination and reaping."""

    def __init__(self, argv, script, env):
        self._supervisor = subprocess.Popen(
            [sys.executable, "-I", "-S", __file__, str(os.getpid()), str(script.fileno()), *argv],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            pass_fds=(script.fileno(),), env=env,
        )
        with self._supervisor.stdout as ready:
            pid = ready.readline()
        if not pid:
            self.kill()
            self.wait()
            raise OSError(f"could not start supervised GNUbg at {argv[0]!r}")
        self.pid = int(pid)

    def poll(self):
        return self._supervisor.poll()

    def kill(self):
        self._supervisor.stdin.close()

    def wait(self):
        try:
            return self._supervisor.wait()
        finally:
            self._supervisor.stdin.close()


def _exit_event(pid):
    return select.kevent(pid, filter=select.KQ_FILTER_PROC, fflags=select.KQ_NOTE_EXIT)


def _supervise(owner_pid, script_fd, argv):
    with closing(select.kqueue()) as events:
        # Watch before spawning. Even a worker killed during startup leaves no engine.
        events.control([_exit_event(owner_pid),
                        select.kevent(sys.stdin.fileno(), filter=select.KQ_FILTER_READ)], 0)
        if os.getppid() != owner_pid:
            return
        with os.fdopen(script_fd, "rb") as script:
            engine = subprocess.Popen(argv, stdin=script, stdout=subprocess.DEVNULL)
        try:
            events.control([_exit_event(engine.pid)], 0)
            print(engine.pid, flush=True)
            # Wake on owner death, a normal close of the control pipe, or engine exit.
            events.control(None, 1)
        finally:
            engine.kill()
            engine.wait()


if __name__ == "__main__":
    _supervise(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3:])
