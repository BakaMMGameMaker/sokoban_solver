#include <algorithm>
#include <array>
#include <bitset>
#include <fstream>
#include <iostream>
#include <limits>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

constexpr size_t MAX_CELLS = 2000;
constexpr int INF = 1e9;
constexpr int ROW_DIRECTIONS[4] = {1, -1, 0, 0};
constexpr int COL_DIRECTIONS[4] = {0, 0, 1, -1};
constexpr char MOVE[4] = {'D', 'U', 'R', 'L'};

using Cell = std::pair<size_t, size_t>;
using Cells = std::vector<Cell>;
using Grid = std::vector<std::string>;
using IdGrid = std::vector<std::vector<size_t>>;
using CellBits = std::bitset<MAX_CELLS>;
using Int1D = std::vector<int>;
using Int2D = std::vector<Int1D>;
using Bool1D = std::vector<char>;
using Bool2D = std::vector<Bool1D>;

int cast_int(size_t s) { return static_cast<int>(s); }
size_t cast_size_t(int i) { return static_cast<size_t>(i); }

constexpr size_t INVALID_ID = static_cast<size_t>(-1);
constexpr Cell INVALID_POINT = Cell{INVALID_ID, INVALID_ID};

struct CellHash {
    size_t operator()(const Cell &p) const noexcept {
        auto h1 = std::hash<size_t>{}(p.first);
        auto h2 = std::hash<size_t>{}(p.second);
        return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
    }
};

class GridHandle {
public:
private:
    bool valid;
    size_t walkable_cell_count;
    const Grid *grid;
    size_t rows;
    size_t cols;
    Cell start_cell;
    Cells origin_box_cells;
    Cells target_cells;
    Cells id_to_rowcol;        // [cell_id] = {row, col}
    CellBits target_cell_mask; // [cell_id] = 1 or 0: is target cell
    CellBits bad_cell_mask;    // box at bad cell means invalid state
    Int1D min_dist_to_target;  // [cell_id] = dist or -1(bad cell)
    Bool2D walkable;           // which cell is walkable
    Int2D cell_to_target_dist; //[cell_id][target_index]= dist or -1
    IdGrid rowcol_to_id;       // [row][col] = id

    GridHandle(const Grid *grid)
        : valid(true), walkable_cell_count(0), grid(grid), rows(grid->size()), cols(rows ? grid->back().size() : 0),
          start_cell({INVALID_ID, INVALID_ID}), origin_box_cells(), target_cells(), id_to_rowcol(), target_cell_mask(),
          bad_cell_mask(), min_dist_to_target(), walkable(rows, Bool1D(cols)), cell_to_target_dist(),
          rowcol_to_id(rows, std::vector<size_t>(cols, INVALID_ID)) {
        build();
    }

public:
    static GridHandle get_grid_handle(const std::vector<std::string> &grid) { return GridHandle(&grid); }

    void invalidate() noexcept { valid = false; }
    bool is_valid() const noexcept { return valid; }
    bool is_cell_in_grid(int row, int col) const noexcept {
        return !(row < 0 || cast_size_t(row) >= rows || col < 0 || cast_size_t(col) >= cols);
    }
    bool is_cell_in_grid(const Cell &cell) const noexcept {
        auto [row, col] = cell;
        return is_cell_in_grid(row, col);
    }
    bool is_walkable(int row, int col) const noexcept {
        return is_cell_in_grid(row, col) && walkable[cast_size_t(row)][cast_size_t(col)];
    }
    bool is_walkable(const Cell &cell) const noexcept {
        auto [row, col] = cell;
        return is_walkable(row, col);
    }
    bool is_walkable(size_t id) const noexcept {
        auto [row, col] = rowcol_of_id(id);
        return is_walkable(row, col);
    }
    // no out of range check, what you get is equal to grid[row][col] == '#'
    bool is_wall(size_t row, size_t col) const noexcept { return walkable[row][col] == 0; }
    bool is_wall(const Cell &cell) const noexcept {
        auto [row, col] = cell;
        return is_wall(row, col);
    }
    bool is_target(size_t row, size_t col) const noexcept {
        size_t id = id_of_rowcol(row, col);
        return is_target(id);
    }
    bool is_target(const Cell &cell) const noexcept {
        auto [row, col] = cell;
        return is_target(row, col);
    }
    bool is_target(size_t id) const noexcept { return target_cell_mask.test(id); }
    bool is_bad_cell(size_t id) const noexcept { return bad_cell_mask.test(id); }
    bool is_bad_cell(int row, int col) const noexcept {
        size_t id = id_of_rowcol_int(row, col);
        if (id == INVALID_ID) return true;
        return bad_cell_mask.test(id);
    }
    size_t id_of_rowcol(size_t row, size_t col) const noexcept { return rowcol_to_id[row][col]; }
    // return cell's id, INVALID_ID if cell is not walkable
    size_t id_of_rowcol_int(int row, int col) const noexcept {
        if (row < 0 || row >= cast_int(rows) || col < 0 || col >= cast_int(cols)) return INVALID_ID;
        return id_of_rowcol(cast_size_t(row), cast_size_t(col));
    }
    size_t id_count() const noexcept { return walkable_cell_count; }
    size_t box_count() const noexcept { return origin_box_cells.size(); }
    size_t target_count() const noexcept { return target_cells.size(); }
    Cell rowcol_of_id(size_t id) const noexcept { return id_to_rowcol[id]; }
    Cell get_start_point() const noexcept { return start_cell; }
    const Cells &get_target_cells() const noexcept { return target_cells; }
    const Cells &get_origin_box_cells() const noexcept { return origin_box_cells; }
    const CellBits &get_target_mask() const noexcept { return target_cell_mask; }
    const Int1D &get_min_dist_to_target() const noexcept { return min_dist_to_target; }
    const Int2D &get_cell_to_target_dist() const noexcept { return cell_to_target_dist; }
    std::pair<int, int> next_rowcol(int row, int col, size_t direction) const noexcept {
        return {row + ROW_DIRECTIONS[direction], col + COL_DIRECTIONS[direction]};
    }
    std::pair<int, int> prev_rowcol(int row, int col, size_t direction) const noexcept {
        return {row - ROW_DIRECTIONS[direction], col - COL_DIRECTIONS[direction]};
    }
    size_t next_id(int row, int col, size_t direction) const noexcept {
        auto [next_row, next_col] = next_rowcol(row, col, direction);
        return id_of_rowcol_int(next_row, next_col);
    }
    size_t prev_id(int row, int col, size_t direction) const noexcept {
        auto [prev_row, prev_col] = prev_rowcol(row, col, direction);
        return id_of_rowcol_int(prev_row, prev_col);
    }

    // if there is multiple start points, invalidate
    void set_start(Cell p) noexcept {
        if (start_cell == INVALID_POINT) start_cell = p;
        else invalidate();
    }
    void add_box(Cell p) noexcept { origin_box_cells.push_back(p); }
    void add_target(Cell p) noexcept { target_cells.push_back(p); }
    void set_walkable(size_t row, size_t col) noexcept {
        walkable[row][col] = 1;
        ++walkable_cell_count;
    }

    // return four 2x2 cells with given cell as center
    // all 2x2 cells keep the order of: left up, right up, left down, right down
    std::array<std::array<Cell, 4>, 4> get_four_2x2_cells(size_t id) {
        // there's no need to do out-of-range checks
        auto [center_row, center_col] = rowcol_of_id(id);
        std::array<std::array<Cell, 4>, 4> result;
        int int_center_row = cast_int(center_row);
        int int_center_col = cast_int(center_col);

        std::array<Cell, 4> buffer;

        // left up, up, left, self
        buffer[0] = {int_center_row - 1, int_center_col - 1};
        buffer[1] = {int_center_row - 1, int_center_col};
        buffer[2] = {int_center_row, int_center_col - 1};
        buffer[3] = {int_center_row, int_center_col};
        result[0] = buffer;

        // up, right up, self, right
        buffer[0] = {int_center_row - 1, int_center_col};
        buffer[1] = {int_center_row - 1, int_center_col + 1};
        buffer[2] = {int_center_row, int_center_col};
        buffer[3] = {int_center_row, int_center_col + 1};
        result[1] = buffer;

        // left, self, left down, down
        buffer[0] = {int_center_row, int_center_col - 1};
        buffer[1] = {int_center_row, int_center_col};
        buffer[2] = {int_center_row + 1, int_center_col - 1};
        buffer[3] = {int_center_row + 1, int_center_col};
        result[2] = buffer;

        // self, right, down, right down
        buffer[0] = {int_center_row, int_center_col};
        buffer[1] = {int_center_row, int_center_col + 1};
        buffer[2] = {int_center_row + 1, int_center_col};
        buffer[3] = {int_center_row + 1, int_center_col + 1};
        result[3] = buffer;

        return result;
    }

private:
    void build() noexcept {
        if (rows <= 2 || cols <= 2 || !process_lines() || origin_box_cells.size() > target_cells.size() ||
            start_cell == INVALID_POINT) {
            invalidate();
            return;
        }

        // be careful abount their order
        build_id();                    // 1
        build_target_mask();           // 2
        reverse_bfs();                 // 3
        compute_cell_to_target_dist(); // 4
    }

    // build id_to_rowcol and rowcol_to_id
    void build_id() noexcept {
        int id = 0;
        id_to_rowcol.reserve(id_count());
        for (size_t row = 0; row < rows; ++row) {
            for (size_t col = 0; col < cols; ++col) {
                if (walkable[row][col]) {
                    id_to_rowcol.push_back({row, col});
                    rowcol_to_id[row][col] = id++;
                }
            }
        }
    }

    void compute_cell_to_target_dist() {
        size_t num_targets = target_cells.size();
        cell_to_target_dist.assign(id_count(), Int1D(num_targets, -1));
        for (size_t target_index = 0; target_index < num_targets; ++target_index) {
            size_t target_cell_id = id_of_rowcol(target_cells[target_index].first, target_cells[target_index].second);
            std::deque<size_t> q;
            q.push_back(target_cell_id);
            cell_to_target_dist[target_cell_id][target_index] = 0;
            while (!q.empty()) {
                size_t cell_id = q.front();
                q.pop_front();
                auto [current_row, current_col] = rowcol_of_id(cell_id);
                for (size_t direction = 0; direction < 4; ++direction) {
                    auto [prev_row, prev_col] = next_rowcol(cast_int(current_row), cast_int(current_col), direction);
                    auto [pprev_row, pprev_col] = next_rowcol(cast_int(prev_row), cast_int(prev_col), direction);
                    if (!is_walkable(prev_row, prev_col) || !is_walkable(pprev_row, pprev_col)) continue;
                    size_t prev_cell_id = id_of_rowcol(cast_size_t(prev_row), cast_size_t(prev_col));
                    if (cell_to_target_dist[prev_cell_id][target_index] != -1) continue; // visited
                    cell_to_target_dist[prev_cell_id][target_index] = cell_to_target_dist[cell_id][target_index] + 1;
                    q.push_back(prev_cell_id);
                }
            }
        }
    }

    // make sure this is called after build_id
    void build_target_mask() noexcept {
        for (auto [row, col] : target_cells) { target_cell_mask.set(id_of_rowcol(row, col)); }
    }

    // build bad cell mask and min pushes to target
    void reverse_bfs() noexcept {
        bad_cell_mask.set();
        min_dist_to_target.assign(id_count(), -1);
        std::queue<size_t> q;
        // push every target id
        for (auto [target_row, target_col] : target_cells) {
            size_t target_cell_id = id_of_rowcol(target_row, target_col);
            bad_cell_mask.reset(target_cell_id);
            min_dist_to_target[target_cell_id] = 0;
            q.push(target_cell_id);
        }
        while (!q.empty()) {
            size_t cell_id = q.front();
            q.pop();
            auto [current_row, current_col] = rowcol_of_id(cell_id);
            for (size_t direction = 0; direction < 4; ++direction) {
                auto [prev_row, prev_col] = prev_rowcol(cast_int(current_row), cast_int(current_col), direction);
                auto [pprev_row, pprev_col] = prev_rowcol(cast_int(prev_row), cast_int(prev_col), direction);
                if (!is_walkable(prev_row, prev_col) || !is_walkable(pprev_row, pprev_col)) continue;
                size_t prev_cell_id = id_of_rowcol(cast_size_t(prev_row), cast_size_t(prev_col));
                // if the cell is already good cell, that means it was visited
                if (!bad_cell_mask.test(prev_cell_id)) continue;
                bad_cell_mask.reset(prev_cell_id);
                min_dist_to_target[prev_cell_id] = min_dist_to_target[cell_id] + 1;
                q.push(prev_cell_id);
            }
        }
    }

    // process lines and return if grid is valid
    bool process_lines() noexcept {
        for (size_t i = 1; i < rows - 1; ++i) {
            if (!process_one_line(grid->at(i), i)) return false;
        }
        return true;
    }

    // process one grid line return false if grid is invalid
    bool process_one_line(const std::string &line, size_t row) {
        size_t cols = line.size();
        for (size_t col = 1; col < cols - 1; ++col) {
            char c = line[col];
            if (c == '#') continue;
            if (c == 'S') {
                if (get_start_point().first != INVALID_ID) return false;
                set_start({row, col});
            } else if (c == 'B') {
                add_box({row, col});
            } else if (c == 'T') {
                add_target({row, col});
            } else if (c == 'R') {
                add_box({row, col});
                add_target({row, col});
            }
            set_walkable(row, col);
        }
        return true;
    }
};

class State {
    friend bool operator==(const State &lhs, const State &rhs) noexcept {
        return lhs.player_cell_id == rhs.player_cell_id && lhs.box_mask == rhs.box_mask;
    }

private:
    GridHandle *gh;
    CellBits box_mask;     // which cells have box now
    size_t player_cell_id; // where player is at current state

    State(GridHandle *gh, size_t player_cell_id) noexcept : gh(gh), box_mask(), player_cell_id(player_cell_id) {}

public:
    State(const State &) = default;
    State(State &&other) : gh(other.gh), box_mask(std::move(other.box_mask)), player_cell_id(other.player_cell_id) {
        other.gh = nullptr;
        other.player_cell_id = INVALID_ID;
    }
    State &operator=(const State &) = default;
    State &operator=(State &&other) {
        if (this != &other) {
            gh = other.gh;
            other.gh = nullptr;
            box_mask = std::move(other.box_mask);
            player_cell_id = other.player_cell_id;
            other.player_cell_id = INVALID_ID;
        }
        return *this;
    }

    static State get_init_state(GridHandle *gh, size_t player_cell_id) noexcept {
        State init(gh, player_cell_id);
        init.set_box_mask_with_grid();
        return init;
    }
    void update_box_mask(size_t old_box_id, size_t new_box_id) { box_mask.reset(old_box_id).set(new_box_id); }
    size_t get_player_cell_id() const noexcept { return player_cell_id; }
    void set_player_cell_id(size_t id) noexcept { player_cell_id = id; }
    bool is_box(const Cell &cell) const noexcept {
        auto [row, col] = cell;
        return is_box(gh->id_of_rowcol(row, col));
    }
    bool is_box(int row, int col) const noexcept {
        size_t id = gh->id_of_rowcol_int(row, col);
        return id == INVALID_ID ? false : is_box(id);
    }
    bool is_box(size_t id) const noexcept { return box_mask.test(id); }
    const CellBits &get_box_mask() const noexcept { return box_mask; }

    size_t hash() const noexcept {
        size_t h = 0;
        for (size_t i = 0; i < gh->id_count(); ++i) {
            if (!is_box(i)) continue;
            size_t x = std::hash<size_t>{}(i);
            h ^= x + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        }
        size_t player_cell_id_hash = std::hash<size_t>{}(player_cell_id);
        h ^= player_cell_id_hash + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }

    struct StateHasher {
        size_t operator()(State const &s) const noexcept { return s.hash(); }
    };

private:
    void set_box_mask_with_grid() noexcept {
        for (auto [row, col] : gh->get_origin_box_cells()) {
            size_t origin_box_cell_id = gh->id_of_rowcol(row, col);
            box_mask.set(origin_box_cell_id);
        }
    }
};

class StateBFS {

    struct NodeInfo {
        size_t state_id; // the index of state in states
        size_t push_count;
        int g; // = push count (Phase 1) / step cost (Phase 2)
        int f;
        int tie_break; // tie-breaking in min push mode
    };

    struct NodeCompare {
        bool operator()(const NodeInfo &lhs, const NodeInfo &rhs) const noexcept {
            // > instead of <: priority queue's root is the biggest
            if (lhs.f != rhs.f) return lhs.f > rhs.f;
            return lhs.tie_break > rhs.tie_break;
        }
    };

    struct Prev {
        size_t parent_state_id;   // parent state index in states
        size_t push_from_cell_id; // the box-pushing cell from parent state to current state
        char move;                // the box-pushing movement from parent state to current state
    };

    using PriorityQueue = std::priority_queue<NodeInfo, std::vector<NodeInfo>, NodeCompare>;

    GridHandle *gh;
    bool min_push_mode;
    int min_push_walk_step; // step cost calculated by min push astar
    std::vector<State> states;
    Int1D distance_to_cell;              // player's distance to one cell
    std::vector<size_t> prev_cell_of_id; // for getting the move from one cell to next cell
    std::vector<Prev> prevs;             // store information to link one state to its parent state
    std::deque<size_t> q_distance;       // bfs: compute player distance
    PriorityQueue node_priority_queue;
    std::unordered_map<State, int, State::StateHasher> state_to_best_g;

public:
    StateBFS(GridHandle *gh)
        : gh(gh), min_push_mode(true), min_push_walk_step(INF), states(), distance_to_cell(gh->id_count()),
          prev_cell_of_id(gh->id_count()), prevs(), q_distance(), node_priority_queue(), state_to_best_g() {
        states.reserve(1024 * 1024);
        prevs.reserve(1024 * 1024);
        state_to_best_g.reserve(2 * 1024 * 1024);
    }

    std::string solve() {
        std::string min_push_solution = astar();
        if (min_push_solution == "No solution!") return "No solution!";
        min_push_walk_step = min_push_solution.size();
        std::cout << "min push solution: " << min_push_solution << '\n';
        std::cout << "min push walk step: " << min_push_walk_step << '\n';
        reset();
        min_push_mode = false;
        return astar();
    }

private:
    void add_init_state() {
        auto [start_row, start_col] = gh->get_start_point();
        size_t start_id = gh->id_of_rowcol(start_row, start_col);
        State init = State::get_init_state(gh, start_id);
        states.push_back(init);
        prevs.emplace_back(Prev{INVALID_ID, INVALID_ID, 0});
        NodeInfo first_node{0, 0, 0, heuristic(init), compute_tie_break(init)};
        node_priority_queue.emplace(first_node);
        state_to_best_g.emplace(std::move(init), 0);
    }

    void reset() {
        states.clear();
        prevs.clear();
        state_to_best_g.clear();
        PriorityQueue empty;
        node_priority_queue.swap(empty);
        q_distance.clear();
        std::fill(distance_to_cell.begin(), distance_to_cell.end(), -1);
        std::fill(prev_cell_of_id.begin(), prev_cell_of_id.end(), INVALID_ID);
    }

    // 归根结底，是要针对不同的地图来应用不同的策略，不能想着
    // 一种方案解决所有的地图
    // 现在的 tiebreak 方案，对于多层独立子问题的地图就是降维打击
    std::string astar() {
        add_init_state();
        while (!node_priority_queue.empty()) {
            NodeInfo min_f_node = node_priority_queue.top();
            node_priority_queue.pop();
            const State &state = states[min_f_node.state_id];

            // for one cell, you may get a new path with smaller g
            // before old nodes pops, so when you found that
            // node.g > best_g, you should ignore it
            // you might erase a state from the map
            // so if you didnt find the state in the map
            // that node should be ignored
            auto it = state_to_best_g.find(state);
            if (it == state_to_best_g.end() || min_f_node.g > it->second) continue;
            if (state.get_box_mask() == gh->get_target_mask()) return build_route(min_f_node.state_id);

            // 在这里检查 f 是否大于 min push walk step?
            // think abount that, 如果 f 真的大于 min push walk step
            // 你从一开始就不应该把它加到优先队列里面去
            if (!min_push_mode && min_f_node.g + heuristic(state) > min_push_walk_step) continue;

            // note: when reach here, min_f_node.g == state.best_g
            // node in priority queue wont update immediately
            // so min_f_node.g will only >= real best g
            // make sure expand state execute at the end of the loop
            // otherwise using the reference above may crash
            expand_state(min_f_node);
        }
        return "No solution!";
    }

    std::string build_route(size_t goal_state_id) {
        std::vector<size_t> chain;
        chain.reserve(512);
        for (size_t current_state_id = goal_state_id; current_state_id != INVALID_ID;
             current_state_id = prevs[current_state_id].parent_state_id)
            chain.push_back(current_state_id);
        std::reverse(chain.begin(), chain.end());
        std::string route;
        route.reserve(512);
        for (size_t i = 1; i < chain.size(); ++i) {
            size_t parent_state_id = chain[i - 1];
            size_t current_state_id = chain[i];
            const Prev &prev = prevs[current_state_id];
            const State &parent_state = states[parent_state_id];
            compute_player_distance(parent_state);
            std::string seg = get_route(parent_state.get_player_cell_id(), prev.push_from_cell_id);
            route += seg;
            route.push_back(prev.move);
        }
        return route;
    }

    int heuristic(const State &state) {
        const CellBits &box_mask = state.get_box_mask();
        const auto &min_dist_to_target = gh->get_min_dist_to_target();

        std::vector<size_t> unsolved_boxes;
        std::vector<size_t> unsolved_target_indices;
        unsolved_boxes.reserve(gh->box_count());
        unsolved_target_indices.reserve(gh->target_count());
        for (size_t id = 0; id < gh->id_count(); ++id)
            if (box_mask.test(id) && min_dist_to_target[id] > 0) unsolved_boxes.push_back(id);
        for (size_t target_index = 0; target_index < gh->target_count(); ++target_index) {
            size_t target_cell_id = gh->id_of_rowcol(gh->get_target_cells()[target_index].first,
                                                     gh->get_target_cells()[target_index].second);
            if (!box_mask.test(target_cell_id)) unsolved_target_indices.push_back(target_index);
        }
        size_t unsolved_box_count = unsolved_boxes.size();
        size_t unsolved_target_count = unsolved_target_indices.size();
        if (unsolved_box_count > unsolved_target_count) return INF;
        size_t width = std::max(unsolved_box_count, unsolved_target_count);
        Int2D cost(width, Int1D(width, INF));
        for (size_t i = 0; i < width; ++i) {
            for (size_t j = 0; j < width; ++j) {
                int dist = gh->get_cell_to_target_dist()[unsolved_boxes[i]][unsolved_target_indices[j]];
                if (dist >= 0) cost[i][j] = dist;
            }
        }
        int matching_h = hungarian(cost);
        if (matching_h >= INF) return INF;
        if (min_push_mode) return matching_h;

        int min_dist_to_unsolved_box = INF;
        auto [player_row, player_col] = gh->rowcol_of_id(state.get_player_cell_id());
        int int_player_row = cast_int(player_row);
        int int_player_col = cast_int(player_col);
        for (size_t id = 0; id < gh->id_count(); ++id) {
            if (!box_mask.test(id)) continue;
            int d = min_dist_to_target[id];
            if (d > 0) {
                auto [box_row, box_col] = gh->rowcol_of_id(id);
                int dist =
                    std::abs(int_player_row - cast_int(box_row)) + std::abs(int_player_col - cast_int(box_col)) - 1;
                min_dist_to_unsolved_box = dist < min_dist_to_unsolved_box ? dist : min_dist_to_unsolved_box;
            }
        }
        // note: if a state is final state, min dist to unsolved box will be inf here
        // set it to zero to prevent being ignored
        min_dist_to_unsolved_box = min_dist_to_unsolved_box == INF ? 0 : min_dist_to_unsolved_box;
        return matching_h + min_dist_to_unsolved_box;
    }

    void expand_state(const NodeInfo &min_f_node) {
        // copy state and box mask, no const reference, no const reference, no const reference!!!
        // dont edit following two lines!!!
        State state = states[min_f_node.state_id];
        CellBits box_mask = state.get_box_mask();
        compute_player_distance(state);
        for (size_t box_id = 0; box_id < gh->id_count(); ++box_id) {
            if (!box_mask.test(box_id)) continue;
            auto [box_row, box_col] = gh->rowcol_of_id(box_id);
            for (size_t direction = 0; direction < 4; ++direction) {
                size_t push_from_cell_id = gh->prev_id(cast_int(box_row), cast_int(box_col), direction);
                if (push_from_cell_id == INVALID_ID) continue;
                if (distance_to_cell[push_from_cell_id] < 0) continue;

                size_t dest_id = gh->next_id(cast_int(box_row), cast_int(box_col), direction);
                if (dest_id == INVALID_ID) continue;
                if (state.is_box(dest_id)) continue;
                if (gh->is_bad_cell(dest_id)) continue;

                State next_state = state;
                next_state.update_box_mask(box_id, dest_id);
                next_state.set_player_cell_id(box_id);
                if (is_bad_state(next_state)) continue;

                // make sure this executed at the end
                push_next_state(min_f_node, next_state, push_from_cell_id, MOVE[direction]);
            }
        }
    }

    // update next state and push it into states and priority queue
    void push_next_state(const NodeInfo &min_f_node, State &next_state, size_t push_from_cell_id, char move) {
        // notice: step_cost = parent state -> current state, not accumulate step cost
        int g = min_push_mode ? min_f_node.push_count + 1 : min_f_node.g + distance_to_cell[push_from_cell_id] + 1;
        int h = heuristic(next_state);
        if (h >= INF) return;
        if (!min_push_mode && (g + h > min_push_walk_step)) return;
        // there is no difference using min_f_node.g or map.find(state).second
        // because only when min_f_node.g == it->second will these codes executed
        auto [it, inserted] = state_to_best_g.try_emplace(next_state, g);
        if (!inserted && g >= it->second) return;
        it->second = g;
        // the node you push here may be filtered in the future
        size_t next_state_id = states.size();
        int tie_break = compute_tie_break(next_state);
        node_priority_queue.push(NodeInfo{next_state_id, min_f_node.push_count + 1, g, g + h, tie_break});
        states.emplace_back(std::move(next_state)); // no copy
        prevs.emplace_back(Prev{min_f_node.state_id, push_from_cell_id, move});
    }

    int compute_tie_break(const State &state) {
        // if (!min_push_mode) return 0; // let min step mode also use tie break
        int num_completed = 0;

        // - min dist to target wont decrease when player push boxes on other levels
        // encouraging them to keep pushing the same box until it reaches the target
        // - number of completed boxes is given a high weight, encouraging the algorithm
        // to push boxes from one space away from the target to the target, and
        // inhibiting the algorithm from pushing away boxes alreaady on target, or
        // reverting to a state where the current box has not yet been pushed onto
        // the target
        int min_dist_to_target = INF; // the smallest dist to any target among all boxes
        for (size_t id = 0; id < gh->id_count(); ++id) {
            if (!state.is_box(id)) continue;
            int dist = gh->get_min_dist_to_target()[id];
            if (dist == 0) ++num_completed;
            else min_dist_to_target = std::min(min_dist_to_target, dist);
        }
        if (min_dist_to_target == INF) min_dist_to_target = 0;
        return min_dist_to_target - 100 * num_completed;
    }

    // update player's distance to every cell
    void compute_player_distance(const State &state) {
        std::fill(distance_to_cell.begin(), distance_to_cell.end(), -1);
        std::fill(prev_cell_of_id.begin(), prev_cell_of_id.end(), INVALID_ID);
        q_distance.clear();
        size_t start_cell_id = state.get_player_cell_id();
        distance_to_cell[start_cell_id] = 0;
        prev_cell_of_id[start_cell_id] = start_cell_id;
        q_distance.push_back(start_cell_id);

        while (!q_distance.empty()) {
            size_t current_cell_id = q_distance.front();
            q_distance.pop_front();
            auto [current_row, current_col] = gh->rowcol_of_id(current_cell_id);
            for (size_t direction = 0; direction < 4; ++direction) {
                size_t next_cell_id = gh->next_id(cast_int(current_row), cast_int(current_col), direction);
                if (next_cell_id == INVALID_ID) continue;
                if (state.is_box(next_cell_id)) continue;           // view boxes as walls
                if (distance_to_cell[next_cell_id] != -1) continue; // cell was visited
                distance_to_cell[next_cell_id] = distance_to_cell[current_cell_id] + 1;
                prev_cell_of_id[next_cell_id] = current_cell_id;
                q_distance.push_back(next_cell_id);
            }
        }
    }

    // get the route from start cell to target cell with existing prev_cell_of_id
    std::string get_route(size_t start_cell_id, size_t target_cell_id) {
        std::string route;
        size_t current_cell_id = target_cell_id;
        while (current_cell_id != start_cell_id) {
            size_t parent_cell_id = prev_cell_of_id[current_cell_id];
            auto [parent_cell_row, parent_cell_col] = gh->rowcol_of_id(parent_cell_id);
            auto [current_cell_row, current_cell_col] = gh->rowcol_of_id(current_cell_id);
            if (current_cell_row == parent_cell_row + 1) route.push_back('D');
            else if (current_cell_row == parent_cell_row - 1) route.push_back('U');
            else if (current_cell_col == parent_cell_col + 1) route.push_back('R');
            else route.push_back('L');
            current_cell_id = parent_cell_id;
        }
        std::reverse(route.begin(), route.end());
        return route;
    }

    // check if state is solvable
    bool is_bad_state(const State &s) {
        if (contains_2x2_dead(s)) return true;
        // TODO: push components
        return false;
    }

    // TODO: 只有原本为空，但现在出现了箱子附近的3x3区域构成的4个cells才需要判断，不需要对每个箱子进行判断
    bool contains_2x2_dead(const State &s) {
        std::unordered_set<Cell, CellHash> visited; // recording handled left-up corners
        for (size_t id = 0; id < gh->id_count(); ++id) {
            if (s.is_box(id)) {
                auto four_2x2_cells = gh->get_four_2x2_cells(id);
                for (const auto &cells : four_2x2_cells) {
                    // cells[0] is the left up cell in the four cells
                    auto [it, inserted] = visited.insert(cells[0]);
                    if (!inserted) continue;
                    if (is_2x2_deadlock(s, cells)) return true;
                }
            }
        }
        return false;
    }

    bool is_2x2_deadlock(const State &s, const std::array<Cell, 4> &cells) {
        // case 1: all cells are occupied
        // and there is some boxes that
        // is not at target point
        if (is_fully_occupied_2x2_deadlock(s, cells)) return true;
        // other cases are already handled by reverse bfs
        return false;
    }

    bool is_fully_occupied_2x2_deadlock(const State &s, const std::array<Cell, 4> &cells) {
        size_t occupied = 0;
        size_t box_count = 0;
        size_t box_on_target = 0;
        for (const auto &cell : cells) {
            if (gh->is_wall(cell)) {
                ++occupied;
            } else if (s.is_box(cell)) {
                ++occupied;
                ++box_count;
                if (gh->is_target(cell)) ++box_on_target;
            } else {
                return false;
            }
        }
        return occupied == 4 && box_count != box_on_target;
    }

    int hungarian(const Int2D &cost_matrix) {
        int n = cost_matrix.size();
        Int2D A(n + 1, Int1D(n + 1, 0));
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) { A[i + 1][j + 1] = cost_matrix[i][j]; }
        }
        Int1D u(n + 1), v(n + 1), p(n + 1), way(n + 1);
        for (int i = 1; i <= n; ++i) {
            p[0] = i;
            int j0 = 0;
            Int1D minv(n + 1, INF);
            Bool1D used(n + 1, false);
            do {
                used[j0] = true;
                int i0 = p[j0], delta = INF, j1;
                for (int j = 1; j <= n; ++j) {
                    if (!used[j]) {
                        int cur = A[i0][j] - u[i0] - v[j];
                        if (cur < minv[j]) minv[j] = cur, way[j] = j0;
                        if (minv[j] < delta) delta = minv[j], j1 = j;
                    }
                }
                if (delta == INF) return INF;
                for (int j = 0; j <= n; ++j) {
                    if (used[j]) u[p[j]] += delta, v[j] -= delta;
                    else minv[j] -= delta;
                }
                j0 = j1;
            } while (p[j0] != 0);
            do {
                int j1 = way[j0];
                p[j0] = p[j1];
                j0 = j1;
            } while (j0);
        }
        int min_cost = 0;
        for (int j = 1; j <= n; ++j) {
            int i = p[j];
            if (i == 0) return INF;
            min_cost += A[i][j];
        }
        return min_cost;
    }
};

void fill_grid(size_t rows, std::vector<std::string> &grid) {
    grid.clear();
    grid.reserve(rows);
    for (size_t i = 0; i < rows; ++i) {
        std::string line;
        std::cin >> line;
        grid.emplace_back(std::move(line));
    }
}

/**
 * @brief  Read your map from stdin
 * @note   Input format: See project description
 * @param  &grid: You should first resize the grid! Modify it inplace.
 * @retval None
 */
void read_map(std::vector<std::string> &grid) {
    size_t rows, cols;
    std::cin >> cols >> rows;
    fill_grid(rows, grid);
}

/**
 * @brief  Solve the sokoban described by the grid
 * @note   Output string format: See project description
 * @param  &grid: The grid you read by `read_map'
 * @retval
 */
std::string solve(std::vector<std::string> &grid) {
    auto gh = GridHandle::get_grid_handle(grid);
    if (!gh.is_valid()) return "No solution!";
    StateBFS bfs(&gh);
    return bfs.solve();
}

void print_grid_frame(const Grid &original_grid, const Bool2D &is_target_cell, const Bool2D &has_box_on_cell,
                      size_t player_row, size_t player_column) {
    size_t row_count = original_grid.size();
    size_t column_count = row_count ? original_grid[0].size() : 0;

    for (size_t row_index = 0; row_index < row_count; ++row_index) {
        for (size_t column_index = 0; column_index < column_count; ++column_index) {
            if (original_grid[row_index][column_index] == '#') {
                std::cout << '#';
                continue;
            }

            if (row_index == player_row && column_index == player_column) {
                std::cout << 'S';
            } else if (has_box_on_cell[row_index][column_index]) {
                if (is_target_cell[row_index][column_index]) {
                    std::cout << 'R';
                } else {
                    std::cout << 'B';
                }
            } else {
                if (is_target_cell[row_index][column_index]) {
                    std::cout << 'T';
                } else {
                    std::cout << '.';
                }
            }
        }
        std::cout << '\n';
    }
}

void play_route_step_by_step(const Grid &grid, const std::string &route) {
    if (grid.empty()) return;

    size_t row_count = grid.size();
    size_t column_count = grid[0].size();

    Bool2D is_target_cell(row_count, Bool1D(column_count, false));
    Bool2D has_box_on_cell(row_count, Bool1D(column_count, false));

    size_t player_row = 0;
    size_t player_column = 0;
    bool player_found = false;

    for (size_t row_index = 0; row_index < row_count; ++row_index) {
        for (size_t column_index = 0; column_index < column_count; ++column_index) {
            char cell = grid[row_index][column_index];
            if (cell == '#') continue;

            if (cell == 'T' || cell == 'R') { is_target_cell[row_index][column_index] = true; }
            if (cell == 'B' || cell == 'R') { has_box_on_cell[row_index][column_index] = true; }
            if (cell == 'S') {
                player_row = row_index;
                player_column = column_index;
                player_found = true;
            }
        }
    }

    if (!player_found) { throw std::runtime_error("play_route_step_by_step: player 'S' not found in grid"); }

    std::cin.ignore(std::numeric_limits<std::streamsize>::max(), '\n');

    std::cout << "Initial state:\n";
    print_grid_frame(grid, is_target_cell, has_box_on_cell, player_row, player_column);
    std::cout << "Press Enter to start replay...\n";
    std::string dummy_line;
    std::getline(std::cin, dummy_line);

    for (size_t step_index = 0; step_index < route.size(); ++step_index) {
        char move = route[step_index];
        int delta_row = 0;
        int delta_column = 0;

        switch (move) {
        case 'U':
            delta_row = -1;
            delta_column = 0;
            break;
        case 'D':
            delta_row = 1;
            delta_column = 0;
            break;
        case 'L':
            delta_row = 0;
            delta_column = -1;
            break;
        case 'R':
            delta_row = 0;
            delta_column = 1;
            break;
        default:
            throw std::runtime_error(std::string("play_route_step_by_step: invalid move '") + move + "'");
        }

        int next_row_int = cast_int(player_row) + delta_row;
        int next_column_int = cast_int(player_column) + delta_column;

        if (next_row_int < 0 || next_row_int >= cast_int(row_count) || next_column_int < 0 ||
            next_column_int >= cast_int(column_count)) {
            throw std::runtime_error("play_route_step_by_step: move goes out of grid");
        }

        size_t next_row = cast_size_t(next_row_int);
        size_t next_column = cast_size_t(next_column_int);

        if (grid[next_row][next_column] == '#') {
            throw std::runtime_error("play_route_step_by_step: move hits a wall");
        }

        if (has_box_on_cell[next_row][next_column]) {
            int box_next_row_int = next_row_int + delta_row;
            int box_next_column_int = next_column_int + delta_column;

            if (box_next_row_int < 0 || box_next_row_int >= cast_int(row_count) || box_next_column_int < 0 ||
                box_next_column_int >= cast_int(column_count)) {
                throw std::runtime_error("play_route_step_by_step: box pushed out of grid");
            }

            size_t box_next_row = cast_size_t(box_next_row_int);
            size_t box_next_column = cast_size_t(box_next_column_int);

            if (grid[box_next_row][box_next_column] == '#') {
                throw std::runtime_error("play_route_step_by_step: box pushed into wall");
            }
            if (has_box_on_cell[box_next_row][box_next_column]) {
                throw std::runtime_error("play_route_step_by_step: box pushed into another box");
            }

            has_box_on_cell[next_row][next_column] = false;
            has_box_on_cell[box_next_row][box_next_column] = true;
        }

        player_row = next_row;
        player_column = next_column;

        std::cout << "Step " << (step_index + 1) << " / " << route.size() << "  move = " << move << "\n";
        print_grid_frame(grid, is_target_cell, has_box_on_cell, player_row, player_column);

        if (step_index + 1 < route.size()) {
            std::cout << "Press Enter for next step...\n";
            std::getline(std::cin, dummy_line);
        }
    }

    std::cout << "Replay finished.\n";
}

std::string read_route_from_file(const std::string &filename) {
    std::ifstream file_stream(filename);
    if (!file_stream.is_open()) { throw std::runtime_error("Failed to open route file: " + filename); }

    std::string route, line;
    while (std::getline(file_stream, line)) {
        for (char c : line) {
            if (c == 'U' || c == 'D' || c == 'L' || c == 'R') { route.push_back(c); }
        }
    }

    if (route.empty()) { throw std::runtime_error("Route file is empty or contains no valid moves"); }

    return route;
}

// For big cases, paste your answers here (i.e. replace "ans for big 1" with
// your answer) Do not remove the first element, it should be left blank. NOTE:
// Ensure the order is correct! Your answer should look like "UUDDLLRR..."
const std::vector<std::string> answers = {"__leave_this_blank__", "ans for big 1", "ans for big 2", "ans for big 3",
                                          "ans for big 4",        "ans for big 5", "ans for big 6", "ans for big 7",
                                          "ans for big 8",        "ans for big 9", "ans for big 10"};

// Don't modify this.
std::string print_answer(int index) {
    if (index < 1 || index >= (int)answers.size()) { return "invalid"; }
    return answers[(size_t)index];
}
