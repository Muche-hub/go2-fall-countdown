// go2_release: switch off Unitree's own walking program (motion service) so go2_ctrl is the only controller.
// The robot must be LYING DOWN first: it goes limp. Restart the robot to bring Unitree's program back.
// Run: LD_LIBRARY_PATH=/usr/local/lib ./go2_release eno1     (expects "reply code 0, mode now: ''")
#include <unitree/robot/channel/channel_factory.hpp>
#include <unitree/robot/b2/motion_switcher/motion_switcher_client.hpp>
#include <iostream>
#include <thread>
int main(int argc, char** argv) {
  unitree::robot::ChannelFactory::Instance()->Init(0, argc > 1 ? argv[1] : "eno1");
  unitree::robot::b2::MotionSwitcherClient msc; msc.SetTimeout(5.0f); msc.Init();
  std::string form, name;
  int r = msc.CheckMode(form, name); std::cout << "reply code " << r << ", mode now: '" << name << "'" << std::endl;
  while (!name.empty()) { msc.ReleaseMode(); std::this_thread::sleep_for(std::chrono::seconds(1));
    r = msc.CheckMode(form, name); std::cout << "reply code " << r << ", mode now: '" << name << "'" << std::endl; }
  std::cout << "Unitree walking program is OFF" << std::endl;
}
