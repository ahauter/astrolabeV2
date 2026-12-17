const std = @import("std");

/// Cooperative cancellation shared by the scraper, its HTTP client, and the
/// signal handler. Workers check this between requests and while waiting.
pub const Cancel = struct {
    flag: std.atomic.Value(bool) = .init(false),

    pub fn set(self: *Cancel) void {
        self.flag.store(true, .release);
    }

    pub fn isSet(self: *const Cancel) bool {
        return self.flag.load(.acquire);
    }

    pub fn check(self: *const Cancel) error{Canceled}!void {
        if (self.isSet()) return error.Canceled;
    }
};
