#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <net/if.h>

#include <unitree/idl/hg/LowCmd_.hpp>
#include <unitree/idl/hg/LowState_.hpp>
#include <unitree/robot/channel/channel_factory.hpp>
#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>
#include <unitree/robot/g1/loco/g1_loco_api.hpp>
#include <unitree/robot/g1/loco/g1_loco_client.hpp>

namespace {

using Clock = std::chrono::steady_clock;
using LowCmd = unitree_hg::msg::dds_::LowCmd_;
using LowState = unitree_hg::msg::dds_::LowState_;

constexpr std::size_t kMotorCount = 29;
constexpr std::size_t kRightHipPitch = 6;
constexpr std::size_t kRightKnee = 9;
constexpr std::size_t kRightAnklePitch = 10;
constexpr std::size_t kLeftElbow = 18;
constexpr char kConfirmation[] = "SUSPENDED RIGHT LEG G1";
constexpr char kElbowConfirmation[] = "SUSPENDED LEFT ELBOW G1";
constexpr char kUserCmdTopic[] = "rt/user_lowcmd";
constexpr char kLowStateTopic[] = "rt/lowstate";
constexpr double kPi = 3.14159265358979323846;

std::atomic<bool> g_stop_requested{false};

void SignalHandler(int) { g_stop_requested.store(true); }

struct Options {
  std::string iface = "eno2";
  bool execute = false;
  bool suspended = false;
  bool self_test = false;
  bool elbow_test = false;
  // Verified first-probe profile (2026-07-28).  Keeping the ankle at its
  // captured pose avoids exceeding its guarded lower limit in the natural
  // suspended Damping posture.
  double hip_delta = -0.10;
  double knee_delta = 0.20;
  double ankle_delta = 0.0;
  double elbow_delta = -kPi / 6.0;
  double ramp_seconds = 3.0;
  double hold_seconds = 0.5;
  double takeover_hold_seconds = 0.75;
  double rate_hz = 50.0;
};

struct StateSnapshot {
  std::array<double, kMotorCount> q{};
  std::array<double, kMotorCount> dq{};
  Clock::time_point received_at{};
};

[[noreturn]] void UsageError(const std::string& message) {
  throw std::invalid_argument(message + " (use --help for usage)");
}

double ParseDouble(const std::string& option, const char* text) {
  char* end = nullptr;
  const double value = std::strtod(text, &end);
  if (end == text || *end != '\0' || !std::isfinite(value)) {
    UsageError(option + " requires a finite number");
  }
  return value;
}

void PrintUsage(const char* program) {
  std::cout
      << "Usage: " << program << " [options]\n\n"
      << "Dry-run is the default and never initializes DDS or contacts the robot.\n"
      << "A physical test additionally requires --execute, --suspended, and the\n"
      << "interactive phrase: " << kConfirmation << "\n\n"
      << "Options:\n"
      << "  --iface NAME             Robot Ethernet interface (default: eno2)\n"
      << "  --hip-delta RAD          Right hip-pitch offset (default: -0.10)\n"
      << "  --knee-delta RAD         Right knee offset (default: +0.20)\n"
      << "  --ankle-delta RAD        Right ankle-pitch offset (default: 0.00)\n"
      << "  --left-elbow-delta RAD   Select left-elbow-only mode and apply this offset\n"
      << "                           (default when selected: -pi/6, 30 deg extension)\n"
      << "  --ramp-seconds SEC       Cosine ramp each way (default: 3.0)\n"
      << "  --hold-seconds SEC       Hold at lifted pose (default: 0.5)\n"
      << "  --rate-hz HZ             Publish rate, 40..100 (default: 50)\n"
      << "  --suspended              Assert robot is mechanically suspended\n"
      << "  --execute                Permit physical DDS/RPC control\n"
      << "  --self-test              Run offline command/watchdog/restore tests\n"
      << "  -h, --help               Show this help\n";
}

Options ParseArgs(int argc, char** argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto require_value = [&](const std::string& name) -> const char* {
      if (i + 1 >= argc) UsageError(name + " requires a value");
      return argv[++i];
    };

    if (arg == "--iface") {
      options.iface = require_value(arg);
    } else if (arg == "--hip-delta") {
      options.hip_delta = ParseDouble(arg, require_value(arg));
    } else if (arg == "--knee-delta") {
      options.knee_delta = ParseDouble(arg, require_value(arg));
    } else if (arg == "--ankle-delta") {
      options.ankle_delta = ParseDouble(arg, require_value(arg));
    } else if (arg == "--left-elbow-delta") {
      options.elbow_delta = ParseDouble(arg, require_value(arg));
      options.elbow_test = true;
    } else if (arg == "--ramp-seconds") {
      options.ramp_seconds = ParseDouble(arg, require_value(arg));
    } else if (arg == "--hold-seconds") {
      options.hold_seconds = ParseDouble(arg, require_value(arg));
    } else if (arg == "--rate-hz") {
      options.rate_hz = ParseDouble(arg, require_value(arg));
    } else if (arg == "--execute") {
      options.execute = true;
    } else if (arg == "--suspended") {
      options.suspended = true;
    } else if (arg == "--self-test") {
      options.self_test = true;
    } else if (arg == "-h" || arg == "--help") {
      PrintUsage(argv[0]);
      std::exit(0);
    } else {
      UsageError("unknown option: " + arg);
    }
  }
  return options;
}

void ValidateOptions(const Options& o) {
  if (o.iface.empty()) UsageError("--iface cannot be empty");
  if (o.elbow_test) {
    if (std::abs(o.elbow_delta) < 0.05 || std::abs(o.elbow_delta) > kPi / 4.0) {
      UsageError("--left-elbow-delta magnitude must be in [0.05, pi/4] rad");
    }
  } else {
    if (o.hip_delta < -0.30 || o.hip_delta > 0.0) {
      UsageError("--hip-delta must be in [-0.30, 0.0] rad for this test");
    }
    if (o.knee_delta < 0.10 || o.knee_delta > 0.55) {
      UsageError("--knee-delta must be in [0.10, 0.55] rad for this test");
    }
    if (o.ankle_delta < -0.30 || o.ankle_delta > 0.10) {
      UsageError("--ankle-delta must be in [-0.30, 0.10] rad for this test");
    }
  }
  if (o.ramp_seconds < 1.5 || o.ramp_seconds > 10.0) {
    UsageError("--ramp-seconds must be in [1.5, 10.0]");
  }
  if (o.hold_seconds < 0.0 || o.hold_seconds > 5.0) {
    UsageError("--hold-seconds must be in [0.0, 5.0]");
  }
  if (o.rate_hz < 40.0 || o.rate_hz > 100.0) {
    UsageError("--rate-hz must be in [40, 100]");
  }

  // A half-cosine trajectory has maximum derivative pi*delta/(2*T).
  constexpr double kMaxCommandVelocity = 0.35;
  const std::vector<std::pair<const char*, double>> commanded_deltas =
      o.elbow_test
          ? std::vector<std::pair<const char*, double>>{{"left elbow", o.elbow_delta}}
          : std::vector<std::pair<const char*, double>>{
                {"hip", o.hip_delta},
                {"knee", o.knee_delta},
                {"ankle", o.ankle_delta},
            };
  for (const auto& [name, delta] : commanded_deltas) {
    const double max_velocity = kPi * std::abs(delta) / (2.0 * o.ramp_seconds);
    if (max_velocity > kMaxCommandVelocity) {
      UsageError(std::string(name) + " trajectory exceeds the 0.35 rad/s cap");
    }
  }
}

void PrintPlan(const Options& o) {
  auto max_velocity = [&](double delta) {
    return kPi * std::abs(delta) / (2.0 * o.ramp_seconds);
  };
  std::cout << std::fixed << std::setprecision(3)
            << (o.elbow_test ? "G1 suspended left-elbow test plan (DRY RUN)\n"
                             : "G1 suspended right-leg test plan (DRY RUN)\n")
            << "  interface: " << o.iface << "\n"
            << "  command topic: " << kUserCmdTopic << " (all 29 motors)\n"
            << "  required starting FSM: 1 (Damping/PASSIVE)\n";
  if (o.elbow_test) {
    std::cout << "  left elbow [18]:      " << std::showpos << o.elbow_delta
              << " rad (" << (o.elbow_delta * 180.0 / kPi) << " deg), peak "
              << std::noshowpos << max_velocity(o.elbow_delta) << " rad/s\n";
  } else {
    std::cout << "  right hip pitch [6]: " << std::showpos << o.hip_delta
              << " rad, peak " << std::noshowpos << max_velocity(o.hip_delta)
              << " rad/s\n"
              << "  right knee [9]:      " << std::showpos << o.knee_delta
              << " rad, peak " << std::noshowpos << max_velocity(o.knee_delta)
              << " rad/s\n"
              << "  right ankle [10]:    " << std::showpos << o.ankle_delta
              << " rad, peak " << std::noshowpos << max_velocity(o.ankle_delta)
              << " rad/s\n";
  }
  std::cout
            << "  sequence: hold current " << o.takeover_hold_seconds
            << " s -> lift " << o.ramp_seconds << " s -> hold "
            << o.hold_seconds << " s -> return " << o.ramp_seconds
            << " s -> restore internal PASSIVE control\n"
            << "  no foot-load or balance-state gate is used; suspension is an\n"
            << "  explicit operator assertion. Fresh-state, limits, velocity,\n"
            << "  tracking, publish, and restoration checks remain enabled.\n";
}

class StateReceiver {
 public:
  void OnState(const void* data) {
    const auto* msg = static_cast<const LowState*>(data);
    StateSnapshot next;
    for (std::size_t i = 0; i < kMotorCount; ++i) {
      next.q[i] = msg->motor_state().at(i).q();
      next.dq[i] = msg->motor_state().at(i).dq();
    }
    next.received_at = Clock::now();
    std::lock_guard<std::mutex> lock(mutex_);
    latest_ = next;
  }

  std::optional<StateSnapshot> Latest() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return latest_;
  }

 private:
  mutable std::mutex mutex_;
  std::optional<StateSnapshot> latest_;
};

using Publisher = unitree::robot::ChannelPublisher<LowCmd>;

void FillCommand(LowCmd& cmd, const std::array<double, kMotorCount>& target,
                 bool damping_only = false) {
  // Gains follow Unitree's 29-DoF low-level example. Every joint receives an
  // explicit command because user-control owns the complete robot, not a leg.
  constexpr std::array<double, kMotorCount> kp = {
      60, 60, 60, 100, 40, 40, 60, 60, 60, 100, 40, 40, 60, 40, 40,
      40, 40, 40, 40,  40, 40, 40, 40, 40, 40,  40, 40, 40, 40};
  constexpr std::array<double, kMotorCount> kd = {
      1, 1, 1, 2, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1,
      1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};

  for (std::size_t i = 0; i < kMotorCount; ++i) {
    auto& motor = cmd.motor_cmd().at(i);
    // HG MotorCmd uses 1=enabled and 0=disabled in Unitree's full low-level
    // examples.  The stock user_lowcmd example currently leaves this field at
    // its generated default (0), but relying on a service-side override is
    // ambiguous.  Be explicit: both position hold and kd-only handover packets
    // keep the motor enabled. Internal PASSIVE assumes ownership immediately
    // after the handover packet sequence.
    motor.mode(1);
    motor.q(static_cast<float>(target[i]));
    motor.dq(0.0F);
    motor.kp(damping_only ? 0.0F : static_cast<float>(kp[i]));
    motor.kd(static_cast<float>(kd[i]));
    motor.tau(0.0F);
  }
}

template <typename RestoreCall, typename DelayCall>
bool RetryPassiveRestore(RestoreCall&& restore_call, DelayCall&& delay_call,
                         std::ostream& log) {
  for (int attempt = 1; attempt <= 3; ++attempt) {
    const int32_t code = restore_call();
    if (code == 0) return true;
    log << "Restore attempt " << attempt << " failed, code " << code << "\n";
    if (attempt != 3) delay_call();
  }
  return false;
}

class InternalControlRestorer {
 public:
  InternalControlRestorer(unitree::robot::g1::LocoClient& client,
                          Publisher& publisher, LowCmd& command,
                          double rate_hz)
      : client_(client), publisher_(publisher), command_(command),
        period_(std::chrono::duration<double>(1.0 / rate_hz)) {}

  void MarkUserControlActive() { active_ = true; }

  bool Restore() noexcept {
    if (!active_) return true;

    try {
      std::array<double, kMotorCount> ignored{};
      FillCommand(command_, ignored, true);
      for (int i = 0; i < 10; ++i) {
        publisher_.Write(command_);
        std::this_thread::sleep_for(period_);
      }

      const bool restored = RetryPassiveRestore(
          [&]() {
            return client_.SwitchToInternalCtrl(
                unitree::robot::g1::InternalFsmMode::PASSIVE);
          },
          [&]() { std::this_thread::sleep_for(std::chrono::milliseconds(200)); },
          std::cerr);
      if (restored) {
        active_ = false;
        std::cerr << "Internal PASSIVE control restored.\n";
        return true;
      }
    } catch (const std::exception& e) {
      std::cerr << "Exception while restoring internal control: " << e.what()
                << "\n";
    } catch (...) {
      std::cerr << "Unknown exception while restoring internal control.\n";
    }
    return false;
  }

  ~InternalControlRestorer() {
    if (active_ && !Restore()) {
      std::cerr << "CRITICAL: internal-control restoration could not be confirmed. "
                   "Use the remote emergency Damping command immediately.\n";
    }
  }

 private:
  unitree::robot::g1::LocoClient& client_;
  Publisher& publisher_;
  LowCmd& command_;
  std::chrono::duration<double> period_;
  bool active_ = false;
};

bool IsFresh(const StateSnapshot& state) {
  return Clock::now() - state.received_at <= std::chrono::milliseconds(100);
}

bool ValidateStartState(const StateSnapshot& state, std::string& error) {
  double max_speed = 0.0;
  for (std::size_t i = 0; i < kMotorCount; ++i) {
    if (!std::isfinite(state.q[i]) || !std::isfinite(state.dq[i])) {
      error = "non-finite motor state at index " + std::to_string(i);
      return false;
    }
    if (std::abs(state.q[i]) > 6.5) {
      error = "implausible joint position at index " + std::to_string(i);
      return false;
    }
    max_speed = std::max(max_speed, std::abs(state.dq[i]));
  }
  if (max_speed > 1.0) {
    error = "robot is moving too quickly for control handover (max |dq|=" +
            std::to_string(max_speed) + " rad/s)";
    return false;
  }
  return true;
}

bool BuildLiftTarget(const StateSnapshot& state, const Options& o,
                     std::array<double, kMotorCount>& target,
                     std::string& error) {
  target = state.q;
  if (o.elbow_test) {
    target[kLeftElbow] += o.elbow_delta;
    constexpr double lower = -1.0472 + 0.08;
    constexpr double upper = 2.0944 - 0.08;
    if (target[kLeftElbow] < lower || target[kLeftElbow] > upper) {
      error = "left elbow target " + std::to_string(target[kLeftElbow]) +
              " rad is outside the guarded model limit";
      return false;
    }
    return true;
  }
  target[kRightHipPitch] += o.hip_delta;
  target[kRightKnee] += o.knee_delta;
  target[kRightAnklePitch] += o.ankle_delta;

  // Limits from Unitree's G1 29-DoF model, with a 0.05-rad margin.
  constexpr std::array<std::pair<double, double>, 3> limits{{
      {-2.5307 + 0.05, 2.8798 - 0.05},
      {-0.087267 + 0.05, 2.8798 - 0.05},
      {-0.87267 + 0.05, 0.5236 - 0.05},
  }};
  constexpr std::array<std::size_t, 3> joints{
      kRightHipPitch, kRightKnee, kRightAnklePitch};
  constexpr std::array<const char*, 3> names{
      "right hip pitch", "right knee", "right ankle pitch"};
  for (std::size_t i = 0; i < joints.size(); ++i) {
    const double q = target[joints[i]];
    if (q < limits[i].first || q > limits[i].second) {
      error = std::string(names[i]) + " target " + std::to_string(q) +
              " rad is outside the guarded model limit";
      return false;
    }
  }
  return true;
}

class SelectedJointTrackingWatchdog {
 public:
  explicit SelectedJointTrackingWatchdog(double rate_hz,
                                         bool elbow_test = false)
      : trip_samples_(std::max(2, static_cast<int>(std::ceil(0.25 * rate_hz)))),
        joints_(elbow_test ? std::vector<std::size_t>{kLeftElbow}
                           : std::vector<std::size_t>{
                                 kRightHipPitch, kRightKnee,
                                 kRightAnklePitch}),
        names_(elbow_test ? std::vector<std::string>{"left elbow"}
                          : std::vector<std::string>{
                                "right hip pitch", "right knee",
                                "right ankle pitch"}),
        bad_samples_(joints_.size(), 0) {}

  bool Observe(const std::array<double, kMotorCount>& desired,
               const StateSnapshot& actual, std::string& error) {
    constexpr double kTripError = 0.15;
    constexpr double kResetError = 0.12;

    for (std::size_t i = 0; i < joints_.size(); ++i) {
      const double joint_error =
          std::abs(desired[joints_[i]] - actual.q[joints_[i]]);
      if (joint_error > kTripError) {
        ++bad_samples_[i];
      } else if (joint_error < kResetError) {
        bad_samples_[i] = 0;
      }
      if (bad_samples_[i] >= trip_samples_) {
        error = names_[i] +
                " failed to track for 0.25 s (error " +
                std::to_string(joint_error) + " rad > 0.15 rad)";
        return false;
      }
    }
    return true;
  }

  int TripSamples() const { return trip_samples_; }

 private:
  const int trip_samples_;
  const std::vector<std::size_t> joints_;
  const std::vector<std::string> names_;
  std::vector<int> bad_samples_;
};

bool PublishPose(Publisher& publisher, LowCmd& command,
                 const StateReceiver& receiver,
                 const std::array<double, kMotorCount>& pose,
                 SelectedJointTrackingWatchdog& selected_watchdog,
                 std::string& error) {
  const auto state = receiver.Latest();
  if (!state || !IsFresh(*state)) {
    error = "lowstate watchdog expired (>100 ms)";
    return false;
  }

  double max_error = 0.0;
  for (std::size_t i = 0; i < kMotorCount; ++i) {
    max_error = std::max(max_error, std::abs(pose[i] - state->q[i]));
  }
  if (max_error > 0.50) {
    error = "whole-body tracking error exceeded 0.50 rad (observed " +
            std::to_string(max_error) + ")";
    return false;
  }
  if (!selected_watchdog.Observe(pose, *state, error)) return false;

  FillCommand(command, pose);
  if (!publisher.Write(command)) {
    error = "DDS publisher rejected rt/user_lowcmd write";
    return false;
  }
  return true;
}

bool RunSegment(const std::string& name, double seconds,
                const std::array<double, kMotorCount>& from,
                const std::array<double, kMotorCount>& to,
                const Options& o, Publisher& publisher, LowCmd& command,
                const StateReceiver& receiver,
                SelectedJointTrackingWatchdog& selected_watchdog,
                std::string& error) {
  std::cout << name << " (" << seconds << " s)\n";
  const auto period = std::chrono::duration<double>(1.0 / o.rate_hz);
  const auto started = Clock::now();
  auto next = started;
  do {
    if (g_stop_requested.load()) {
      error = "operator interrupt";
      return false;
    }
    const auto now = Clock::now();
    if (now > next + std::chrono::milliseconds(50)) {
      error = "control loop missed its deadline by more than 50 ms";
      return false;
    }
    const double elapsed =
        std::chrono::duration<double>(now - started).count();
    const double u = seconds <= 0.0 ? 1.0 : std::clamp(elapsed / seconds, 0.0, 1.0);
    const double blend = 0.5 - 0.5 * std::cos(kPi * u);
    std::array<double, kMotorCount> pose{};
    for (std::size_t i = 0; i < kMotorCount; ++i) {
      pose[i] = from[i] + blend * (to[i] - from[i]);
    }
    if (!PublishPose(publisher, command, receiver, pose, selected_watchdog,
                     error)) {
      return false;
    }

    next += std::chrono::duration_cast<Clock::duration>(period);
    std::this_thread::sleep_until(next);
  } while (Clock::now() - started < std::chrono::duration<double>(seconds));
  return true;
}

int RunOfflineSelfTests() {
  int failures = 0;
  auto expect = [&](bool condition, const char* message) {
    if (!condition) {
      ++failures;
      std::cerr << "SELF-TEST FAIL: " << message << "\n";
    }
  };

  std::array<double, kMotorCount> pose{};
  LowCmd command;
  FillCommand(command, pose, false);
  for (std::size_t i = 0; i < kMotorCount; ++i) {
    expect(command.motor_cmd().at(i).mode() == 1,
           "position-hold MotorCmd.mode must be 1");
  }
  FillCommand(command, pose, true);
  for (std::size_t i = 0; i < kMotorCount; ++i) {
    expect(command.motor_cmd().at(i).mode() == 1,
           "kd-only handover MotorCmd.mode must remain 1");
    expect(command.motor_cmd().at(i).kp() == 0.0F,
           "kd-only handover kp must be zero");
  }

  SelectedJointTrackingWatchdog watchdog(50.0);
  StateSnapshot frozen;
  std::array<double, kMotorCount> desired{};
  desired[kRightKnee] = 0.40;
  std::string error;
  for (int i = 0; i < watchdog.TripSamples() - 1; ++i) {
    expect(watchdog.Observe(desired, frozen, error),
           "selected watchdog tripped before its persistence window");
  }
  expect(!watchdog.Observe(desired, frozen, error),
         "selected watchdog did not catch a frozen knee");

  SelectedJointTrackingWatchdog tracking_ok(50.0);
  StateSnapshot following;
  following.q[kRightHipPitch] = -0.16;
  following.q[kRightKnee] = 0.36;
  following.q[kRightAnklePitch] = -0.16;
  desired[kRightHipPitch] = -0.20;
  desired[kRightKnee] = 0.40;
  desired[kRightAnklePitch] = -0.20;
  error.clear();
  for (int i = 0; i < 100; ++i) {
    expect(tracking_ok.Observe(desired, following, error),
           "selected watchdog rejected normal 0.04-rad lag");
  }

  Options elbow_options;
  elbow_options.elbow_test = true;
  elbow_options.elbow_delta = -kPi / 6.0;
  StateSnapshot elbow_start;
  elbow_start.q[kLeftElbow] = 1.446;
  std::array<double, kMotorCount> elbow_target{};
  error.clear();
  expect(BuildLiftTarget(elbow_start, elbow_options, elbow_target, error),
         "30-degree elbow extension target was rejected");
  expect(std::abs(elbow_target[kLeftElbow] - (1.446 - kPi / 6.0)) < 1e-9,
         "elbow target did not apply exactly one requested delta");
  for (std::size_t joint = 0; joint < kMotorCount; ++joint) {
    if (joint != kLeftElbow) {
      expect(elbow_target[joint] == elbow_start.q[joint],
             "elbow-only target changed another joint");
    }
  }

  SelectedJointTrackingWatchdog elbow_watchdog(50.0, true);
  StateSnapshot frozen_elbow;
  std::array<double, kMotorCount> desired_elbow{};
  desired_elbow[kLeftElbow] = -0.30;
  error.clear();
  for (int i = 0; i < elbow_watchdog.TripSamples() - 1; ++i) {
    expect(elbow_watchdog.Observe(desired_elbow, frozen_elbow, error),
           "elbow watchdog tripped before its persistence window");
  }
  expect(!elbow_watchdog.Observe(desired_elbow, frozen_elbow, error),
         "elbow watchdog did not catch a frozen elbow");

  std::vector<int32_t> responses{3102, 3102, 0};
  std::size_t calls = 0;
  int delays = 0;
  std::ostringstream log;
  const bool restored = RetryPassiveRestore(
      [&]() { return responses.at(calls++); }, [&]() { ++delays; }, log);
  expect(restored, "restore retry path did not accept eventual success");
  expect(calls == 3 && delays == 2,
         "restore retry path used the wrong call/delay count");

  calls = 0;
  delays = 0;
  const bool failed_restore = RetryPassiveRestore(
      [&]() {
        ++calls;
        return int32_t{3102};
      },
      [&]() { ++delays; }, log);
  expect(!failed_restore, "restore retry path accepted three failures");
  expect(calls == 3 && delays == 2,
         "failed restore path used the wrong call/delay count");

  if (failures != 0) {
    std::cerr << failures << " offline self-test assertion(s) failed.\n";
    return 1;
  }
  std::cout << "Offline self-tests passed: motor enable fields, kd-only "
               "handover, selected-joint tracking, and RPC restore retry logic.\n"
            << "No network, DDS, RPC, or robot state was touched.\n";
  return 0;
}

int Execute(const Options& o) {
  if (!o.suspended) {
    throw std::runtime_error(
        "--execute is refused without --suspended; mechanically suspend the G1 first");
  }
  if (if_nametoindex(o.iface.c_str()) == 0) {
    throw std::runtime_error("network interface does not exist: " + o.iface);
  }

  const char* confirmation_phrase =
      o.elbow_test ? kElbowConfirmation : kConfirmation;
  std::cout << "PHYSICAL CONTROL REQUESTED. Confirm all of the following:\n"
            << "  * G1 is mechanically suspended with every foot clear of the floor.\n"
            << "  * Nobody is inside the leg/arm sweep volume.\n"
            << "  * The remote is held and its emergency Damping command is ready.\n"
            << "Type exactly: " << confirmation_phrase << "\n> " << std::flush;
  std::string confirmation;
  std::getline(std::cin, confirmation);
  if (confirmation != confirmation_phrase) {
    throw std::runtime_error("confirmation did not match; no DDS was initialized");
  }

  std::signal(SIGINT, SignalHandler);
  std::signal(SIGTERM, SignalHandler);

  unitree::robot::ChannelFactory::Instance()->Init(0, o.iface);

  StateReceiver receiver;
  auto subscriber = std::make_shared<unitree::robot::ChannelSubscriber<LowState>>(
      kLowStateTopic);
  subscriber->InitChannel(
      [&](const void* msg) { receiver.OnState(msg); }, 10);

  Publisher publisher(kUserCmdTopic);
  publisher.InitChannel();

  unitree::robot::g1::LocoClient client;
  client.SetTimeout(5.0F);
  client.Init();

  const auto wait_deadline = Clock::now() + std::chrono::seconds(3);
  std::optional<StateSnapshot> initial;
  while (Clock::now() < wait_deadline && !g_stop_requested.load()) {
    initial = receiver.Latest();
    if (initial && IsFresh(*initial)) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  if (!initial || !IsFresh(*initial)) {
    throw std::runtime_error("no fresh rt/lowstate received within 3 seconds");
  }

  std::string error;
  if (!ValidateStartState(*initial, error)) {
    throw std::runtime_error("start-state validation failed: " + error);
  }

  int fsm_id = -1;
  const int32_t fsm_code = client.GetFsmId(fsm_id);
  if (fsm_code != 0) {
    throw std::runtime_error("GetFsmId failed with code " +
                             std::to_string(fsm_code));
  }
  if (fsm_id != 1) {
    throw std::runtime_error("FSM must already be 1 (Damping/PASSIVE); observed " +
                             std::to_string(fsm_id));
  }

  std::array<double, kMotorCount> lift{};
  if (!BuildLiftTarget(*initial, o, lift, error)) {
    throw std::runtime_error("target validation failed: " + error);
  }

  std::cout << std::fixed << std::setprecision(3)
            << "Fresh lowstate received; FSM=1. Relative targets:\n";
  if (o.elbow_test) {
    std::cout << "  left elbow " << initial->q[kLeftElbow] << " -> "
              << lift[kLeftElbow] << " rad\n";
  } else {
    std::cout << "  hip " << initial->q[kRightHipPitch] << " -> "
              << lift[kRightHipPitch] << " rad\n"
              << "  knee " << initial->q[kRightKnee] << " -> "
              << lift[kRightKnee] << " rad\n"
              << "  ankle " << initial->q[kRightAnklePitch] << " -> "
              << lift[kRightAnklePitch] << " rad\n";
  }

  LowCmd command;
  FillCommand(command, initial->q, true);
  if (!publisher.Write(command)) {
    throw std::runtime_error("failed to publish pre-handover damping command");
  }

  InternalControlRestorer restorer(client, publisher, command, o.rate_hz);
  const int32_t switch_code = client.SwitchToUserCtrl();
  if (switch_code != 0) {
    throw std::runtime_error("SwitchToUserCtrl failed with code " +
                             std::to_string(switch_code));
  }
  restorer.MarkUserControlActive();
  std::cout << "User control active; all 29 joints held at captured positions.\n";

  SelectedJointTrackingWatchdog selected_watchdog(o.rate_hz, o.elbow_test);
  bool sequence_ok =
      RunSegment("Takeover hold", o.takeover_hold_seconds, initial->q,
                 initial->q, o, publisher, command, receiver,
                 selected_watchdog, error) &&
      RunSegment(o.elbow_test ? "Left-elbow extension"
                              : "Coordinated right-knee lift",
                 o.ramp_seconds, initial->q,
                 lift, o, publisher, command, receiver, selected_watchdog,
                 error) &&
      RunSegment("Lifted-pose hold", o.hold_seconds, lift, lift, o, publisher,
                 command, receiver, selected_watchdog, error) &&
      RunSegment("Return to captured pose", o.ramp_seconds, lift, initial->q,
                 o, publisher, command, receiver, selected_watchdog, error) &&
      RunSegment("Final hold", 0.50, initial->q, initial->q, o, publisher,
                 command, receiver, selected_watchdog, error);

  const bool restored = restorer.Restore();
  if (!restored) {
    std::cerr << "CRITICAL: could not confirm restoration. Trigger remote "
                 "Damping immediately.\n";
    return 8;
  }
  if (!sequence_ok) {
    std::cerr << "Sequence aborted: " << error << "\n";
    return g_stop_requested.load() ? 130 : 7;
  }

  std::cout << "Test complete: the "
            << (o.elbow_test ? "left elbow" : "leg")
            << " returned to its captured pose and the robot returned to "
               "internal PASSIVE control.\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options options = ParseArgs(argc, argv);
    ValidateOptions(options);
    if (options.self_test) return RunOfflineSelfTests();
    PrintPlan(options);
    if (!options.execute) {
      std::cout << "Dry run only: no network, DDS, RPC, or robot state was touched.\n";
      return 0;
    }
    return Execute(options);
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 2;
  }
}
