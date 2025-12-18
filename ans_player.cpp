#include "sokoban.hpp"
#include <fstream>
#include <string>

int main() {
    Grid grid;
    read_map(grid);

    std::string route = read_route_from_file("route.txt");

    play_route_step_by_step(grid, route);
    return 0;
}
