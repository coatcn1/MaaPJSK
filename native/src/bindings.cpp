#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <stdexcept>
#include <string>
#include <vector>

#include "maabangdream/minitouch_client.hpp"
#include "maabangdream/minitouch_log.hpp"

namespace py = pybind11;
using mbdr::TouchLatencyOffsets;

namespace {

struct Event {
    double time;
    int order, contact, x, y, index;
    std::string kind;
};

class Timeline {
public:
    explicit Timeline(const py::list& source) {
        std::array<bool, 10> active{};
        for (const auto item : source) {
            const auto value = item.cast<py::dict>();
            Event event{value["time"].cast<double>(), value["order"].cast<int>(),
                value["contact"].cast<int>(), value["x"].cast<int>(), value["y"].cast<int>(),
                static_cast<int>(events_.size()), value["kind"].cast<std::string>()};
            if (!std::isfinite(event.time) || event.contact < 0 || event.contact >= 10
                || event.x < 0 || event.x >= 1280 || event.y < 0 || event.y >= 720) {
                throw std::invalid_argument("谱面触控参数无效");
            }
            events_.push_back(event);
        }
        std::stable_sort(events_.begin(), events_.end(), [](const Event& a, const Event& b) {
            return a.time == b.time ? a.order < b.order : a.time < b.time;
        });
        for (const auto& event : events_) {
            if (event.kind == "down" && !active[event.contact]) active[event.contact] = true;
            else if (event.kind == "up" && active[event.contact]) active[event.contact] = false;
            else if (event.kind != "move" || !active[event.contact])
                throw std::invalid_argument("谱面触点生命周期无效");
        }
        if (events_.empty() || std::any_of(active.begin(), active.end(), [](bool v) { return v; }))
            throw std::invalid_argument("谱面为空或结束后仍有触点");
    }

    void start(double epoch, double now, int offset_ms) {
        if (started_ || !std::isfinite(epoch) || !std::isfinite(now)
            || std::abs(offset_ms) > 600) throw std::invalid_argument("Native 开场参数无效");
        epoch_ = epoch + offset_ms / 1000.0;
        if (epoch_ + events_.front().time < now - .020)
            throw std::runtime_error("第一音时刻已过，拒绝从歌曲中途开始");
        tail_ = now;
        started_ = true;
    }

    bool try_set_tap_feedback_phase(double value_ms, double now, std::size_t confirmed_actions) {
        if (!started_ || !std::isfinite(value_ms) || !std::isfinite(now)
            || std::abs(value_ms) > 60.0 || std::abs(value_ms - tap_ms_) > 45.0 + 1e-9)
            throw std::invalid_argument("普通单键判定反馈无效或超过单步限幅");
        if (!try_phase(value_ms + visual_ms_, now, confirmed_actions)) return false;
        tap_ms_ = value_ms;
        return true;
    }

    bool try_set_visual_clock_phase(double value_ms, double now, std::size_t confirmed_actions) {
        if (!started_ || !std::isfinite(value_ms) || !std::isfinite(now)
            || std::abs(value_ms) > 180 || std::abs(value_ms - visual_ms_) > 120.0 + 1e-9)
            throw std::invalid_argument("视觉相位无效或超过单步限幅");
        if (!try_phase(value_ms + tap_ms_, now, confirmed_actions)) return false;
        visual_ms_ = value_ms;
        return true;
    }

    py::object next(double now) { return publish(now, 0.0); }

    py::object next_for_feedback(double now, double delta_ms) {
        if (!std::isfinite(delta_ms) || std::abs(delta_ms) > 120)
            throw std::invalid_argument("待调整相位无效");
        return publish(now, delta_ms / 1000.0);
    }

    std::size_t sent() const { return position_; }
    int underflows() const { return underflows_; }

private:
    bool try_phase(double value_ms, double now, std::size_t confirmed_actions) {
        // 只使用已经出队并取得回执的边界；失败立即交回正常补队列，不等待安全窗口。
        if (std::abs(value_ms) > 200 || position_ == phase_position_ || position_ == events_.size()
            || confirmed_actions != position_
            || tail_ - now < .030
            || std::any_of(published_active_.begin(), published_active_.end(), [](bool v) { return v; }))
            return false;
        const double target = epoch_ + events_[position_].time + value_ms / 1000.0;
        if (target < tail_ + .120 || target < now + .150) return false;
        phase_ms_ = value_ms;
        phase_position_ = position_;
        phase_activated_ = true;
        return true;
    }

    double feedback_boundary(double minimum, double end, double delta) const {
        // 仅改变尚未编译的分块位置。最后一个 UP 后留出回执时间，不拆和弦、滑键或长按。
        auto active = published_active_;
        const double origin = epoch_ + phase_ms_ / 1000.0;
        for (auto i = position_; i + 1 < events_.size(); ++i) {
            const auto& event = events_[i];
            const double last = origin + event.time;
            if (last + .087 > end) break;
            if (event.kind == "down") active[event.contact] = true;
            if (event.kind != "up") continue;
            active[event.contact] = false;
            const double next = origin + events_[i + 1].time;
            const double boundary = std::min(end, gap_end(last, next, delta));
            if (boundary >= minimum && boundary >= last + .087
                && std::none_of(active.begin(), active.end(), [](bool v) { return v; })) return boundary;
        }
        return end;
    }

    static double gap_end(double last, double next, double delta) {
        return std::min({last + .130, next - .006, next + delta - .121});
    }

    py::object publish(double now, double delta) {
        if (!started_ || !std::isfinite(now)) throw std::runtime_error("Native 尚未锁定开场");
        if (position_ == events_.size() || tail_ - now > .200) return py::none();
        if (chunks_ && now - tail_ > .180) throw std::runtime_error("Native 队列断粮超过 180 ms");
        double idle_end = tail_;
        if (delta && position_ && tail_ - now > .080
            && std::none_of(published_active_.begin(), published_active_.end(), [](bool v) { return v; })) {
            const double origin = epoch_ + phase_ms_ / 1000.0;
            const double last = origin + events_[position_ - 1].time;
            const double next = origin + events_[position_].time;
            // 原窗口恰好截止在抬手之后时，只补空隙内尚未发布的等待，不提前编译下一键。
            const double boundary = gap_end(last, next, delta);
            if (boundary >= last + .087 && boundary >= tail_ + .012) idle_end = boundary;
            else if (next + delta >= tail_ + .120) return py::none();
        }
        if (chunks_ && now > tail_ + .030) ++underflows_;
        const double start = tail_;
        double end = std::min(std::max(start, now) + .500,
            std::max(start, epoch_ + events_.back().time + phase_ms_ / 1000.0));
        // 已排队的时间也计入余量，不因原半秒分块的起点恰巧落在空隙前就错过它。
        if (idle_end > start) end = idle_end;
        else if (delta && start >= now) end = feedback_boundary(std::max(now + .250, start + .090), end, delta);
        py::list actions;
        while (position_ < events_.size()
            && std::max(start, epoch_ + events_[position_].time + phase_ms_ / 1000.0) <= end + 1e-9) {
            const auto& event = events_[position_++];
            if (event.kind == "down") published_active_[event.contact] = true;
            else if (event.kind == "up") published_active_[event.contact] = false;
            py::dict row;
            const double planned = epoch_ + event.time;
            // 负修正不能穿过已发布窗口尾部；同时间和弦仍保持同一目标和原顺序。
            row["time"] = !phase_activated_ ? planned : std::max(start, planned + phase_ms_ / 1000.0);
            row["planned_time"] = planned;
            row["game_phase_correction_ms"] = (row["time"].cast<double>() - planned) * 1000.0;
            row["kind"] = event.kind;
            row["contact"] = event.contact; row["x"] = event.x; row["y"] = event.y;
            row["index"] = event.index;
            actions.append(row);
        }
        tail_ = end;
        ++chunks_;
        py::dict result;
        result["sequence"] = chunks_; result["start"] = start; result["end"] = end;
        result["events"] = actions; result["final"] = position_ == events_.size();
        result["game_phase_correction_ms"] = phase_ms_;
        return result;
    }

    std::vector<Event> events_;
    std::array<bool, 10> published_active_{};
    // 初值为零，既拒绝首个动作前改时，也拒绝未确认上一次改时就重复申请。
    std::size_t position_ = 0, phase_position_ = 0;
    double epoch_ = 0, tail_ = 0, phase_ms_ = 0, tap_ms_ = 0, visual_ms_ = 0;
    bool started_ = false, phase_activated_ = false;
    int chunks_ = 0, underflows_ = 0;
};

class ScriptCompiler {
public:
    void set_offsets(TouchLatencyOffsets value) { offsets_ = value; }
    void add_residual_ms(double value) {
        if (!std::isfinite(value)) throw std::invalid_argument("设备耗时补偿无效");
        residual_ += value;
    }
    void confirm_wait_overrun(double overrun_ms) {
        if (!std::isfinite(overrun_ms) || overrun_ms < 0)
            throw std::invalid_argument("设备等待超时量无效");
        // 回执的真实成本已经计入 residual_。这里只授予加速偿还的额度，不能再加一次延迟。
        recovery_ = std::min({recovery_ + overrun_ms, 120.0, std::max(0.0, residual_ - 20.0)});
    }
    void cancel_recovery() { recovery_ = 0; }
    py::dict compile(const py::dict& chunk, int max_x, int max_y, int rotation) {
        if (max_x <= 0 || max_y <= 0 || rotation < 0 || rotation > 3)
            throw std::invalid_argument("设备触摸面无效");
        auto active = active_;
        double residual = residual_, loss = loss_, recovery = recovery_;
        double recovered = 0;
        double cursor = chunk["start"].cast<double>();
        std::vector<std::string> lines;
        py::list receipts;
        std::array<bool, 10> pending_contacts{};
        auto account = [&](double cost) { residual += offsets_.interval_ms + cost; };
        auto commit = [&]() {
            if (lines.empty() || lines.back() != "c") { account(0); lines.push_back("c"); }
            pending_contacts.fill(false);
        };
        auto wait = [&](double until) {
            double gap_ms = (until - cursor) * 1000.0;
            if (gap_ms <= 1e-6) return;
            // 与参考引擎一致，欠账和整数等待误差跨块保留，绝对谱面游标不随取整漂移。
            account(offsets_.wait_ms);
            // 已测得的等待成本也需偿还；只限于实际存在的正向等待，负向仍限制为 1 ms。
            const double positive_budget = std::min(gap_ms, 1.0 + std::max(0.0, offsets_.wait_ms + offsets_.interval_ms));
            // 预留滑键和短按的稳定时间。正常补偿已占用的间隔不能再交给突发恢复。
            const double normal = std::clamp(residual, -1.0, positive_budget);
            const double excess = std::max(0.0, residual - normal - 20.0);
            const double room = std::max(0.0, gap_ms - normal - std::clamp(loss, -2.0, 2.0) - 12.0);
            const double extra = std::min({recovery, excess / 10.0, 3.0, room});
            const double adjustment = normal + extra;
            recovered += extra;
            recovery = std::max(0.0, std::min(recovery, excess) - extra);
            residual -= adjustment;
            const double compensated = gap_ms - adjustment;
            double remaining = std::max(0.0, compensated - std::clamp(loss, -2.0, 2.0));
            int emitted = 0, count = 0;
            while (remaining > 1e-6) {
                const double piece = std::min(250.0, remaining);
                const int rounded = static_cast<int>(std::lround(piece));
                if (rounded > 0) { commit(); lines.push_back("w " + std::to_string(rounded)); emitted += rounded; ++count; }
                remaining -= piece;
            }
            residual += (count - 1) * (offsets_.wait_ms + offsets_.interval_ms);
            loss += emitted - compensated;
            cursor = until;
        };
        const auto events = chunk["events"].cast<py::list>();
        for (const auto item : events) {
            const auto event = item.cast<py::dict>();
            const double when = event["time"].cast<double>();
            const std::string kind = event["kind"].cast<std::string>();
            const int contact = event["contact"].cast<int>();
            if (contact < 0 || contact >= 10 || !std::isfinite(when))
                throw std::invalid_argument("窗口触控参数无效");
            // 相同时间的和弦合并提交；复用同一触点时先提交抬起，避免覆盖生命周期。
            if (when > cursor + 1e-9) { commit(); wait(when); }
            if (pending_contacts[contact]) commit();
            pending_contacts[contact] = true;
            int x = event["x"].cast<int>(), y = event["y"].cast<int>();
            int mapped_x = x, mapped_y = y;
            if (rotation == 1) { mapped_x = max_x - 1 - y; mapped_y = x; }
            if (rotation == 2) { mapped_x = max_x - 1 - x; mapped_y = max_y - 1 - y; }
            if (rotation == 3) { mapped_x = y; mapped_y = max_y - 1 - x; }
            if (kind != "up" && (mapped_x < 0 || mapped_x > max_x || mapped_y < 0 || mapped_y > max_y))
                throw std::invalid_argument("旋转后的触控坐标超出设备范围");
            std::string command;
            if (kind == "down" && !active[contact]) {
                active[contact] = true; account(offsets_.down_ms); command = "d";
            } else if (kind == "up" && active[contact]) {
                active[contact] = false; account(offsets_.up_ms); command = "u";
            } else if (kind == "move" && active[contact]) {
                account(offsets_.move_ms); command = "m";
            } else throw std::invalid_argument("窗口触点生命周期无效");
            py::dict receipt;
            receipt["line"] = lines.size(); receipt["time"] = when; receipt["index"] = event["index"];
            receipt["planned_time"] = event.contains("planned_time") ? event["planned_time"] : event["time"];
            receipt["game_phase_correction_ms"] = (when - receipt["planned_time"].cast<double>()) * 1000.0;
            receipts.append(receipt);
            command += " " + std::to_string(contact);
            if (kind != "up") command += " " + std::to_string(mapped_x) + " " + std::to_string(mapped_y) + " 50";
            lines.push_back(command);
        }
        commit(); wait(chunk["end"].cast<double>()); commit();
        if (chunk["final"].cast<bool>() && std::any_of(active.begin(), active.end(), [](bool v) { return v; }))
            throw std::runtime_error("Native 最后一块仍有触点");
        active_ = active; residual_ = residual; loss_ = loss; recovery_ = recovery;
        py::dict result; result["lines"] = lines; result["receipts"] = receipts;
        result["extra_recovered_ms"] = recovered;
        return result;
    }
private:
    std::array<bool, 10> active_{};
    TouchLatencyOffsets offsets_;
    double residual_ = 0, loss_ = 0, recovery_ = 0;
};

}

PYBIND11_MODULE(maapjsk_native, module) {
    module.def("version", []() { return "1.4.0"; });
    py::class_<Timeline>(module, "Timeline").def(py::init<py::list>())
        .def("start", &Timeline::start).def("next", &Timeline::next)
        .def("try_set_tap_feedback_phase", &Timeline::try_set_tap_feedback_phase)
        .def("try_set_visual_clock_phase", &Timeline::try_set_visual_clock_phase)
        .def("next_for_feedback", &Timeline::next_for_feedback)
        .def_property_readonly("sent", &Timeline::sent).def_property_readonly("underflows", &Timeline::underflows);
    py::class_<TouchLatencyOffsets>(module, "TouchLatencyOffsets")
        .def(py::init<>()).def_readwrite("down_ms", &TouchLatencyOffsets::down_ms)
        .def_readwrite("up_ms", &TouchLatencyOffsets::up_ms).def_readwrite("move_ms", &TouchLatencyOffsets::move_ms)
        .def_readwrite("wait_ms", &TouchLatencyOffsets::wait_ms).def_readwrite("interval_ms", &TouchLatencyOffsets::interval_ms);
    py::class_<ScriptCompiler>(module, "ScriptCompiler").def(py::init<>())
        .def("compile", &ScriptCompiler::compile).def("set_offsets", &ScriptCompiler::set_offsets)
        .def("add_residual_ms", &ScriptCompiler::add_residual_ms)
        .def("confirm_wait_overrun", &ScriptCompiler::confirm_wait_overrun)
        .def("cancel_recovery", &ScriptCompiler::cancel_recovery);
    py::class_<mbdr::MinitouchClient>(module, "MinitouchClient").def(py::init<>())
        .def("connect", &mbdr::MinitouchClient::connect, py::call_guard<py::gil_scoped_release>())
        .def("publish", [](mbdr::MinitouchClient& self, const std::string& value) {
            py::gil_scoped_release release; return self.publish(value);
        })
        .def("receive", &mbdr::MinitouchClient::receive, py::call_guard<py::gil_scoped_release>())
        .def("close", &mbdr::MinitouchClient::close)
        .def_property_readonly("connected", &mbdr::MinitouchClient::connected)
        .def_property_readonly("last_publish_diagnostics", [](const mbdr::MinitouchClient& self) {
            const auto d = self.last_publish_diagnostics(); py::dict result;
            result["payload_bytes"] = d.payload_bytes; result["send_calls"] = d.send_calls;
            result["sent_bytes"] = d.sent_bytes; result["success"] = d.success; return result;
        });
    module.def("parse_minitouch_log", [](const std::string& line) -> py::object {
        mbdr::MinitouchLogEvent event;
        if (!mbdr::parse_minitouch_log(line, &event)) return py::none();
        py::dict result; result["start_ms"] = event.start_ms; result["end_ms"] = event.end_ms;
        result["cost_ms"] = event.cost_ms; result["command"] = event.command; return result;
    });
    py::class_<mbdr::LatencyCalibrator>(module, "LatencyCalibrator").def(py::init<>())
        .def("observe", [](mbdr::LatencyCalibrator& self, const py::dict& value) {
            self.observe({value["start_ms"].cast<double>(), value["end_ms"].cast<double>(),
                value["cost_ms"].cast<double>(), value["command"].cast<std::string>()});
        })
        .def_property_readonly("offsets", &mbdr::LatencyCalibrator::offsets)
        .def_property_readonly("sample_counts", [](const mbdr::LatencyCalibrator& self) {
            const auto c = self.sample_counts(); py::dict result;
            result["down"] = c.down; result["up"] = c.up; result["move"] = c.move;
            result["wait"] = c.wait; result["interval"] = c.interval; return result;
        })
        .def("correction_ms", &mbdr::LatencyCalibrator::correction_ms)
        .def("reset", &mbdr::LatencyCalibrator::reset);
}
