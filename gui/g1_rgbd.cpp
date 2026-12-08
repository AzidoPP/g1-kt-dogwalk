// Optional Orin-side RGB-D source for a D435i without a ROS camera publisher.
#include <librealsense2/rs.hpp>
#include <chrono>
#include <cstdio>
#include <stdexcept>

static void write_image(const rs2::video_frame& frame, int row_bytes) {
    if (!frame || frame.get_width() != 640 || frame.get_height() != 480)
        throw std::runtime_error("unexpected camera dimensions");
    auto data = static_cast<const unsigned char*>(frame.get_data());
    for (int row = 0; row < 480; ++row)
        if (std::fwrite(data + row * frame.get_stride_in_bytes(), 1, row_bytes, stdout)
                != static_cast<size_t>(row_bytes))
            throw std::runtime_error("viewer disconnected");
}

int main() try {
    rs2::pipeline camera;
    rs2::config cfg;
    cfg.enable_stream(RS2_STREAM_COLOR, 640, 480, RS2_FORMAT_BGR8, 30);
    cfg.enable_stream(RS2_STREAM_DEPTH, 640, 480, RS2_FORMAT_Z16, 30);
    camera.start(cfg);
    rs2::align to_color(RS2_STREAM_COLOR);
    auto next = std::chrono::steady_clock::now();
    while (true) {
        auto frames = camera.wait_for_frames();
        auto now = std::chrono::steady_clock::now();
        if (now < next) continue;
        next = now + std::chrono::milliseconds(250);
        auto aligned = to_color.process(frames);
        auto depth = aligned.get_depth_frame();
        auto color = aligned.get_color_frame();
        if (!color || !depth) continue;
        std::printf("RGBD1 %.9g\n", depth.get_units());
        write_image(color, 640*3);
        write_image(depth, 640*2);
        std::fflush(stdout);
    }
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
