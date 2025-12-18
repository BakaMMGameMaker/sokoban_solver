#include "sokoban.hpp"
#include <iostream>

int main() {
    std::vector<std::string> grid;
    read_map(grid);
    std::cout << solve(grid);
}