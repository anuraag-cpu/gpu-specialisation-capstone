// Minimal, dependency-free PGM (P2/P5, 8-bit) reader and writer.
// Keeping image I/O free of FreeImage/OpenCV means the project builds in any
// CUDA lab environment with nothing but the CUDA toolkit installed.
#ifndef PGM_H
#define PGM_H

#include <cctype>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

namespace pgm {

inline void skipWhitespaceAndComments(std::istream &in) {
  for (;;) {
    int c = in.peek();
    if (c == EOF) return;
    if (c == '#') {
      std::string line;
      std::getline(in, line);
    } else if (std::isspace(c)) {
      in.get();
    } else {
      return;
    }
  }
}

// Reads an 8-bit grayscale PGM. Returns false on any malformed input.
inline bool read(const std::string &path, std::vector<unsigned char> &pixels,
                 int &width, int &height) {
  std::ifstream in(path.c_str(), std::ios::binary);
  if (!in) return false;

  std::string magic;
  in >> magic;
  if (magic != "P5" && magic != "P2") return false;

  int maxValue = 0;
  skipWhitespaceAndComments(in);
  in >> width;
  skipWhitespaceAndComments(in);
  in >> height;
  skipWhitespaceAndComments(in);
  in >> maxValue;
  if (!in || width <= 0 || height <= 0 || maxValue <= 0 || maxValue > 255) {
    return false;
  }
  in.get();  // exactly one whitespace byte separates header from raster

  const size_t count = static_cast<size_t>(width) * static_cast<size_t>(height);
  pixels.assign(count, 0);

  if (magic == "P5") {
    in.read(reinterpret_cast<char *>(&pixels[0]), static_cast<std::streamsize>(count));
    if (static_cast<size_t>(in.gcount()) != count) return false;
  } else {
    for (size_t i = 0; i < count; ++i) {
      int value = 0;
      in >> value;
      if (!in) return false;
      pixels[i] = static_cast<unsigned char>(value < 0 ? 0 : (value > 255 ? 255 : value));
    }
  }
  return true;
}

// Writes an 8-bit binary (P5) PGM.
inline bool write(const std::string &path, const std::vector<unsigned char> &pixels,
                  int width, int height) {
  if (width <= 0 || height <= 0) return false;
  if (pixels.size() < static_cast<size_t>(width) * static_cast<size_t>(height)) return false;

  std::ofstream out(path.c_str(), std::ios::binary);
  if (!out) return false;
  out << "P5\n" << width << " " << height << "\n255\n";
  out.write(reinterpret_cast<const char *>(&pixels[0]),
            static_cast<std::streamsize>(static_cast<size_t>(width) * static_cast<size_t>(height)));
  return out.good();
}

}  // namespace pgm

#endif  // PGM_H
