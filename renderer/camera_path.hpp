#pragma once
// Camera path of an animation (--camera-path): keyframes read from a text file
// and joined by a monotone cubic, so the camera neither jumps in speed at a
// keyframe nor overshoots the values asked for.

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <istream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

struct CameraPath {
    enum Channel { R, THETA, PHI, LOOK, FOV, CHANNELS };
    using Pose = std::array<double, CHANNELS>;

    std::vector<double> t;      // seconds, strictly increasing
    std::vector<Pose> poses;    // degrees and units of M, as on the command line
    std::array<bool, CHANNELS> given{};

    double duration() const { return t.back() - t.front(); }

    // u in [0,1] along the whole path. Angles are taken as written: 0 to 360 is
    // a full turn, not a camera at rest.
    Pose at(double u) const {
        const double x = t.front() + std::clamp(u, 0.0, 1.0)*duration();
        if (t.size() == 1) return poses[0];
        size_t i = size_t(std::upper_bound(t.begin(), t.end(), x) - t.begin());
        i = std::clamp<size_t>(i, 1, t.size() - 1) - 1;
        const double h = t[i+1] - t[i], s = (x - t[i])/h;
        Pose out;
        for (int c = 0; c < CHANNELS; ++c) {
            const double y0 = poses[i][c], y1 = poses[i+1][c];
            out[c] = y0 + (y1 - y0)*s*s*(3 - 2*s)
                   + h*s*(1 - s)*(slope(i, c)*(1 - s) - slope(i+1, c)*s);
        }
        return out;
    }

    // The first line that is not a comment names the columns; those left out
    // keep the value of the command line.
    static CameraPath parse(std::istream& in, const Pose& base) {
        static const std::array<const char*, CHANNELS> names{"r", "theta", "phi", "look", "fov"};
        CameraPath path;
        std::vector<int> columns;   // channel, or -1 for the time
        std::string line;
        for (int number = 1; std::getline(in, line); ++number) {
            const auto fail = [&](const std::string& what) {
                throw std::invalid_argument("--camera-path, line " + std::to_string(number) + ": " + what);
            };
            line.resize(std::min(line.size(), line.find('#')));
            std::istringstream row(line);
            std::vector<std::string> words;
            for (std::string w; row >> w;) words.push_back(w);
            if (words.empty()) continue;
            if (columns.empty()) {
                bool time = false;
                for (const auto& w : words) {
                    const int c = int(std::find(names.begin(), names.end(), w) - names.begin());
                    if (w == "t" ? time : c == CHANNELS || path.given[c])
                        fail("unknown or repeated column '" + w + "' (expected t r theta phi look fov)");
                    if (w == "t") time = true; else path.given[c] = true;
                    columns.push_back(w == "t" ? -1 : c);
                }
                if (!time) fail("the column t (seconds) is missing");
                continue;
            }
            if (words.size() != columns.size())
                fail("expected " + std::to_string(columns.size()) + " values");
            Pose pose = base;
            double time = 0;
            for (size_t i = 0; i < words.size(); ++i) {
                size_t used = 0;
                double value = 0;
                try { value = std::stod(words[i], &used); } catch (const std::exception&) { used = 0; }
                if (used != words[i].size() || !std::isfinite(value)) fail("'" + words[i] + "' is not a number");
                (columns[i] < 0 ? time : pose[columns[i]]) = value;
            }
            if (!path.t.empty() && time <= path.t.back()) fail("times must increase");
            if (pose[THETA] < 0 || pose[THETA] > 180) fail("theta must lie between 0 and 180");
            if (pose[FOV] <= 0 || pose[FOV] >= 180) fail("fov must lie between 0 and 180");
            path.t.push_back(time);
            path.poses.push_back(pose);
        }
        if (path.t.size() < 2) throw std::invalid_argument("--camera-path: at least two keyframes are needed");
        return path;
    }

    static CameraPath load(const std::string& file, const Pose& base) {
        std::ifstream in(file);
        if (!in) throw std::invalid_argument("--camera-path: cannot read '" + file + "'");
        return parse(in, base);
    }

private:
    double secant(size_t i, int c) const { return (poses[i+1][c] - poses[i][c])/(t[i+1] - t[i]); }

    // Fritsch-Butland: weighted harmonic mean of the two secants, zero at a
    // turning point; the ends keep the speed of their own segment.
    double slope(size_t i, int c) const {
        const size_t last = t.size() - 1;
        if (i == 0) return secant(0, c);
        if (i == last) return secant(last - 1, c);
        const double a = secant(i-1, c), b = secant(i, c);
        if (a*b <= 0) return 0;
        const double ha = t[i] - t[i-1], hb = t[i+1] - t[i];
        return 3*(ha + hb)/((2*hb + ha)/a + (hb + 2*ha)/b);
    }
};
