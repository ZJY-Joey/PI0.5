from teleop_ur10e_rtde.driver import Robotiq2F85SocketGripper as BaseGripper


class Robotiq2F85SocketGripper(BaseGripper):
    def stop(self):
        self._set_var("GTO", 0)
