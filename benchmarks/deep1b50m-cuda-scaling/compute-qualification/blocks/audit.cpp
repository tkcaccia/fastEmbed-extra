#include "pair-directory.hpp"
int main(int argc, char** argv) try {
  if (argc!=3) throw std::runtime_error("usage: audit directory rows");
  diag::Graph(argv[1],std::stoul(argv[2])).audit();
} catch(const std::exception& e) {
  std::cerr<<e.what()<<std::endl;return 1;
}
