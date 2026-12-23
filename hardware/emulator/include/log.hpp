// log.hpp - logging over SystemC's report handler.
//
// Thin wrappers so every module reports the same way, with severity and
// simulation time handled by SystemC.
#pragma once

#include <systemc>

#include <string>

namespace emu {

// Message id (the "tag" column in SystemC report output); `who` scopes a message.
inline constexpr const char* kMsgId = "emu";

namespace detail {
inline std::string tagged(const std::string& who, const std::string& msg) {
    return who.empty() ? msg : ("[" + who + "] " + msg);
}
}  // namespace detail

inline void log_info(const std::string& who, const std::string& msg) {
    SC_REPORT_INFO(kMsgId, detail::tagged(who, msg).c_str());
}
inline void log_warn(const std::string& who, const std::string& msg) {
    SC_REPORT_WARNING(kMsgId, detail::tagged(who, msg).c_str());
}
inline void log_error(const std::string& who, const std::string& msg) {
    SC_REPORT_ERROR(kMsgId, detail::tagged(who, msg).c_str());
}

}  // namespace emu
