// go2_rec: listen to rt/lowstate and write one CSV row every 20 ms (50 Hz). Sends nothing to the robot.
// Build: mkdir build && cd build && cmake .. && make
// Run:   LD_LIBRARY_PATH=/usr/local/lib ./go2_rec eno1 <label>      -> ~/go2_shadow/<date>_<label>.csv
#include <unitree/robot/channel/channel_subscriber.hpp>
#include <unitree/idl/go2/LowState_.hpp>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <ctime>
#include <mutex>
#include <string>
#include <thread>
using namespace unitree::robot;
using LS = unitree_go::msg::dds_::LowState_;
static std::mutex mtx; static LS last; static bool have = false; static long n = 0;
static std::atomic<bool> run{true};
void on_low(const void* m) { std::lock_guard<std::mutex> g(mtx); last = *(const LS*)m; have = true; n++; }
int main(int argc, char** argv) {
  if (argc < 3) { printf("usage: go2_rec <network, e.g. eno1> <label>\n"); return 1; }
  std::signal(SIGINT, [](int) { run = false; });
  ChannelFactory::Instance()->Init(0, argv[1]);
  ChannelSubscriber<LS> sub("rt/lowstate"); sub.InitChannel(on_low, 1);
  char date[32]; time_t tt = time(nullptr); strftime(date, sizeof date, "%Y%m%d_%H%M%S", localtime(&tt));
  std::string dir = std::string(getenv("HOME")) + "/go2_shadow"; std::system(("mkdir -p " + dir).c_str());
  std::string path = dir + "/" + date + "_" + argv[2] + ".csv";
  FILE* f = fopen(path.c_str(), "w");
  fprintf(f, "t,gyro_x,gyro_y,gyro_z,acc_x,acc_y,acc_z,quat_w,quat_x,quat_y,quat_z");
  for (int i = 0; i < 12; i++) fprintf(f, ",q_%d", i);
  for (int i = 0; i < 12; i++) fprintf(f, ",dq_%d", i);
  fprintf(f, ",foot_0,foot_1,foot_2,foot_3,vx,vy,wz,body_height,mode,gait\n");
  printf("writing %s  (Ctrl+C to stop)\n", path.c_str());
  auto t0 = std::chrono::steady_clock::now(), next = t0; long rows = 0, lastn = 0; int k = 0;
  while (run) {
    next += std::chrono::milliseconds(20); std::this_thread::sleep_until(next);
    LS m; { std::lock_guard<std::mutex> g(mtx); if (!have) continue; m = last; }
    double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    auto& im = m.imu_state();
    fprintf(f, "%.4f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f", t,
            im.gyroscope()[0], im.gyroscope()[1], im.gyroscope()[2],
            im.accelerometer()[0], im.accelerometer()[1], im.accelerometer()[2],
            im.quaternion()[0], im.quaternion()[1], im.quaternion()[2], im.quaternion()[3]);
    for (int i = 0; i < 12; i++) fprintf(f, ",%.6f", m.motor_state()[i].q());
    for (int i = 0; i < 12; i++) fprintf(f, ",%.6f", m.motor_state()[i].dq());
    for (int i = 0; i < 4; i++) fprintf(f, ",%d", (int)m.foot_force()[i]);
    fprintf(f, ",,,,,,\n"); rows++;
    if (++k % 250 == 0) { printf("rows %ld  lowstate msgs/5s %ld\n", rows, n - lastn); lastn = n; fflush(f); }
  }
  fclose(f); printf("\nsaved %ld rows to %s\n", rows, path.c_str());
}
