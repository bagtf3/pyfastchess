#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include <cstdint>
#include <algorithm>
#include <sstream>
#include <cstring> 
#include <memory>
#include "backend.hpp"
#include "mcts.hpp"
#include "cache.hpp"
#include "flat_cache.hpp"
#include "singleton_registry.hpp"
#include "scout.hpp"

namespace py = pybind11;

// wrapper: stacked frames using bitboard encoder (8,8,14 * num_frames)
static py::array_t<uint8_t> stacked_planes_bitboards(const backend::Board& b, int num_frames = 5) {
    auto v = backend::stacked_planes_bytes_bitboards(b, num_frames);
    py::ssize_t H = 8, W = 8, C = 14;
    std::vector<py::ssize_t> shape = { H, W, C * static_cast<py::ssize_t>(num_frames) };
    py::array_t<uint8_t> arr(shape);
    // ensure three args: dest, src, bytes
    std::memcpy(arr.mutable_data(), v.data(), static_cast<size_t>(v.size() * sizeof(uint8_t)));
    return arr;
}

// wrapper: board_to_lc0_features -> returns np.uint8 array (112, 8, 8)
// Plane 109 holds the raw halfmove clock; divide by 99.0 when converting to float32.
static py::array_t<uint8_t> board_lc0_features_py(const backend::Board& b) {
    auto v = backend::board_to_lc0_features(b);
    py::array_t<uint8_t> arr({ static_cast<py::ssize_t>(112),
                                static_cast<py::ssize_t>(8),
                                static_cast<py::ssize_t>(8) });
    std::memcpy(arr.mutable_data(), v.data(), v.size());
    return arr;
}

template <size_t N>
static py::array_t<float> float_array(const std::array<float, N>& a) {
    py::array_t<float> out(N);
    std::memcpy(out.mutable_data(), a.data(), N * sizeof(float));
    return out;
}

// wrapper: board_to_64_tokens -> returns np.int16 array (64,)
static py::array_t<int16_t> board_to_64_tokens_py(const backend::Board& b) {
    auto arr = backend::board_to_64_tokens(b); // std::array<int16_t,64>
    py::array_t<int16_t> out({ static_cast<py::ssize_t>(64) });
    std::memcpy(out.mutable_data(), arr.data(), 64 * sizeof(int16_t));
    return out;
}

// wrapper: board_to_history_tokens -> returns np.int16 array (K*64 + K + 3,)
static py::array_t<int16_t> history_tokens_py(const backend::Board& b, int K) {
    auto v = backend::board_to_history_tokens(b, K); // std::vector<int16_t>
    py::array_t<int16_t> out({ static_cast<py::ssize_t>(v.size()) });
    std::memcpy(out.mutable_data(), v.data(), v.size() * sizeof(int16_t));
    return out;
}

// b encoded as one np.uint8 row, by encoding name ("xc0h", "xc0ha", "xc0-bpa")
static py::array_t<uint8_t> encode_py(const backend::Board& b,
                                      const std::string& encoding) {
    int kind;
    if (encoding == "xc0h") kind = backend::ENC_XC0H;
    else if (encoding == "xc0ha") kind = backend::ENC_XC0HA;
    else if (encoding == "xc0-bpa") kind = backend::ENC_XC0BPA;
    else throw std::invalid_argument("encode: unknown encoding '" + encoding + "'");
    const size_t w = backend::leaf_encoding_width(kind);
    py::array_t<uint8_t> out({ static_cast<py::ssize_t>(w) });
    backend::Board tmp = b;
    backend::encode_leaf_row(kind, tmp, out.mutable_data());
    return out;
}

static py::array_t<uint8_t> attack_counts_py(const backend::Board& b) {
    py::array_t<uint8_t> out({ static_cast<py::ssize_t>(12), static_cast<py::ssize_t>(64) });
    backend::attack_counts(b.raw_board(), out.mutable_data());
    return out;
}

// wrapper returning np.uint8 array of shape (1858,) -- debug/inspection only
std::vector<uint8_t> legal_move_mask_py(const backend::Board &b) {
    auto lm = b.legal_move_mask();
    std::vector<uint8_t> mask(1858, 0);
    for (const auto& p : lm.uci_idx_pairs)
        mask[p.second] = 1;
    return mask;
}


// A pending leaf's cache key at its position bd, keyed now if it has none.
static uint64_t leaf_key(const MCTSTree& t, MCTSNode* n, const backend::Board& bd) {
    if (n->zobrist == 0) n->zobrist = t.node_key(bd);
    return n->zobrist;
}

class MCTSForest {
public:
    void add_tree(py::object tree) {
        trees_.push_back(std::move(tree));
    }

    void pop_tree(py::object tree) {
        trees_.erase(
            std::remove_if(trees_.begin(), trees_.end(),
                [&tree](const py::object& o) { return o.is(tree); }),
            trees_.end());
    }

    // Drain all pending nodes from all trees and encode into a single batch.
    // Returns (keys_np[N] uint64, boards_np[N,64] int16).
    // N=0 returns empty arrays — caller should check shape[0] before inferring.
    py::tuple get_all_encoded() {
        struct Entry { MCTSNode* node; MCTSTree* tree; };
        std::vector<Entry> entries;
        entries.reserve(trees_.size() * 16);

        for (auto& obj : trees_) {
            MCTSTree& tree = obj.cast<MCTSTree&>();
            std::vector<MCTSNode*> nodes = tree.pop_pending_to_inflight();
            for (MCTSNode* n : nodes) {
                if (!n) continue;
                entries.push_back({n, &tree});
            }
        }

        const py::ssize_t N = static_cast<py::ssize_t>(entries.size());
        py::array_t<uint64_t> keys_np({N});
        py::array_t<int16_t>  boards_np({N, static_cast<py::ssize_t>(64)});

        auto k = keys_np.mutable_unchecked<1>();
        auto b = boards_np.mutable_unchecked<2>();

        for (py::ssize_t i = 0; i < N; ++i) {
            std::array<int16_t, 64> tokens;
            entries[i].tree->with_board(entries[i].node, [&](const backend::Board& bd) {
                k(i) = leaf_key(*entries[i].tree, entries[i].node, bd);
                tokens = backend::board_to_64_tokens(bd);
            });
            for (py::ssize_t j = 0; j < 64; ++j)
                b(i, j) = tokens[j];
        }

        return py::make_tuple(keys_np, boards_np);
    }

    // Drain all pending nodes and encode as LC0 features.
    // Returns (keys_np[N] uint64, features_np[N,112,8,8] uint8).
    py::tuple get_all_lc0_features() {
        struct Entry { MCTSNode* node; MCTSTree* tree; };
        std::vector<Entry> entries;
        entries.reserve(trees_.size() * 16);

        for (auto& obj : trees_) {
            MCTSTree& tree = obj.cast<MCTSTree&>();
            std::vector<MCTSNode*> nodes = tree.pop_pending_to_inflight();
            for (MCTSNode* n : nodes) {
                if (!n) continue;
                entries.push_back({n, &tree});
            }
        }

        const py::ssize_t N = static_cast<py::ssize_t>(entries.size());
        py::array_t<uint64_t> keys_np({N});
        py::array_t<uint8_t>  features_np({N,
            static_cast<py::ssize_t>(112),
            static_cast<py::ssize_t>(8),
            static_cast<py::ssize_t>(8)});

        auto k = keys_np.mutable_unchecked<1>();
        auto f = features_np.mutable_unchecked<4>();

        for (py::ssize_t i = 0; i < N; ++i) {
            std::vector<uint8_t> feat;
            entries[i].tree->with_board(entries[i].node, [&](const backend::Board& bd) {
                k(i) = leaf_key(*entries[i].tree, entries[i].node, bd);
                feat = backend::board_to_lc0_features(bd);
            });
            for (py::ssize_t p = 0; p < 112; ++p)
                for (py::ssize_t r = 0; r < 8; ++r)
                    for (py::ssize_t c = 0; c < 8; ++c)
                        f(i, p, r, c) = feat[p * 64 + r * 8 + c];
        }

        return py::make_tuple(keys_np, features_np);
    }

    // Drain all pending nodes and encode as compact history tokens.
    // Returns (keys_np[N] uint64, tokens_np[N, HISTORY_WIDTH] int16).
    // Leaves carry the tokens their descent wrote; any other leaf is encoded
    // here.
    py::tuple get_all_history_tokens() {
        struct Entry { MCTSNode* node; MCTSTree* tree; const uint8_t* row; };
        std::vector<Entry> entries;
        entries.reserve(trees_.size() * 16);

        for (auto& obj : trees_) {
            MCTSTree& tree = obj.cast<MCTSTree&>();
            std::vector<MCTSNode*> nodes = tree.pop_pending_to_inflight();
            for (size_t i = 0; i < nodes.size(); ++i) {
                if (!nodes[i]) continue;
                entries.push_back({nodes[i], &tree, tree.popped_tokens(i)});
            }
        }

        const py::ssize_t N = static_cast<py::ssize_t>(entries.size());
        const py::ssize_t W = static_cast<py::ssize_t>(backend::HISTORY_WIDTH);
        py::array_t<uint64_t> keys_np({N});
        py::array_t<int16_t>  tokens_np({N, W});

        auto k = keys_np.mutable_unchecked<1>();
        auto t = tokens_np.mutable_unchecked<2>();

        for (py::ssize_t i = 0; i < N; ++i) {
            const Entry& e = entries[i];
            if (e.row && e.node->zobrist) {
                k(i) = e.node->zobrist;
                for (py::ssize_t j = 0; j < W; ++j)
                    t(i, j) = e.row[j];
                continue;
            }
            std::vector<int16_t> tok;
            e.tree->with_board(e.node, [&](const backend::Board& bd) {
                k(i) = leaf_key(*e.tree, e.node, bd);
                tok = backend::board_to_history_tokens(bd, backend::HISTORY_K);
            });
            for (py::ssize_t j = 0; j < W; ++j)
                t(i, j) = tok[j];
        }

        return py::make_tuple(keys_np, tokens_np);
    }

    // Drain all pending nodes as the trees' leaf rows (set_leaf_encoding).
    // Returns (keys_np[N] uint64, rows_np[N, W] uint8); every tree must use
    // the same encoding. Leaves without a descent row are encoded here.
    py::tuple get_all_leaf_rows() {
        struct Entry { MCTSNode* node; MCTSTree* tree; const uint8_t* row; };
        std::vector<Entry> entries;
        entries.reserve(trees_.size() * 16);
        int kind = -1;

        for (auto& obj : trees_) {
            MCTSTree& tree = obj.cast<MCTSTree&>();
            if (kind < 0) kind = tree.leaf_encoding();
            if (tree.leaf_encoding() != kind)
                throw std::runtime_error("get_all_leaf_rows: mixed leaf encodings");
            std::vector<MCTSNode*> nodes = tree.pop_pending_to_inflight();
            for (size_t i = 0; i < nodes.size(); ++i) {
                if (!nodes[i]) continue;
                entries.push_back({nodes[i], &tree, tree.popped_row(i)});
            }
        }

        const size_t w = backend::leaf_encoding_width(kind);
        if (kind >= 0 && w == 0)
            throw std::runtime_error("get_all_leaf_rows: trees write no rows");
        const py::ssize_t N = static_cast<py::ssize_t>(entries.size());
        py::array_t<uint64_t> keys_np({N});
        py::array_t<uint8_t>  rows_np({N, static_cast<py::ssize_t>(w)});
        uint64_t* k = keys_np.mutable_data();
        uint8_t* r = rows_np.mutable_data();

        for (py::ssize_t i = 0; i < N; ++i) {
            const Entry& e = entries[i];
            uint8_t* dst = r + i * w;
            if (e.row && e.node->zobrist) {
                k[i] = e.node->zobrist;
                std::memcpy(dst, e.row, w);
                continue;
            }
            e.tree->with_board(e.node, [&](const backend::Board& bd) {
                k[i] = leaf_key(*e.tree, e.node, bd);
                backend::Board tmp = bd;
                backend::encode_leaf_row(kind, tmp, dst);
            });
        }

        return py::make_tuple(keys_np, rows_np);
    }

    void resolve_all_inflight() {
        for (auto& obj : trees_) {
            MCTSTree& tree = obj.cast<MCTSTree&>();
            tree.resolve_inflight();
        }
    }

    size_t size() const { return trees_.size(); }

private:
    std::vector<py::object> trees_;
};

// Every SearchParams field plus the derived *_on_ flags, by name.
static py::dict params_to_dict(const SearchParams& p) {
    py::dict d;
#define X(type, name, def) d[#name] = p.name;
    SEARCH_PARAMS(X)
#undef X
#define X(name) d[#name] = p.name;
    SEARCH_FLAGS(X)
#undef X
    return d;
}

// Writes each named field into p. Unknown names and the derived flags raise.
static void params_update(SearchParams& p, const py::dict& d) {
    for (auto kv : d) {
        const auto k = kv.first.cast<std::string>();
#define X(type, name, def) \
        if (k == #name) { p.name = kv.second.cast<type>(); continue; }
        SEARCH_PARAMS(X)
#undef X
        throw py::key_error("unknown or read-only search param: " + k);
    }
}

// params: None, a dict or a SearchParams; kw wins over params.
static SearchParams params_merge(SearchParams p, const py::object& params,
                                 const py::kwargs& kw) {
    if (py::isinstance<SearchParams>(params))
        p = params.cast<SearchParams>();
    else if (!params.is_none())
        params_update(p, params.cast<py::dict>());
    params_update(p, kw);
    return p;
}

PYBIND11_MODULE(_core, m) {
    m.doc() = "pyfastchess core bindings";

    py::class_<backend::Board>(m, "Board")
          .def(py::init<>(), "Create a board at the standard start position.")
          .def(py::init<const std::string&>(), py::arg("fen"),
               "Create a board from a FEN string.")
          .def("fen", &backend::Board::fen, py::arg("include_counters") = true,
               "Return the position as a FEN string. If include_counters is False,\n"
               "omits the halfmove and fullmove counters.")
          .def("hash", &backend::Board::hash,
               "Return the 64-bit incremental Zobrist key (fast).")
          .def("zobrist_full", &backend::Board::zobrist_full,
               "Recompute the 64-bit Zobrist key from scratch (slow).")
          .def("cache_key",
               py::overload_cast<>(&backend::Board::cache_key, py::const_),
               "hash() salted by repetition count and halfmove-clock bucket "
               "(the key the MCTS caches use).")
          .def("legal_moves", &backend::Board::legal_moves,
               "Return legal moves as a list of UCI strings.")

          .def("push_uci", &backend::Board::push_uci, py::arg("uci"),
               "Play a UCI move on the board. Returns False if invalid.")
          .def("unmake", &backend::Board::unmake,
               "Unmake the last move.")

          .def("is_capture", &backend::Board::is_capture, py::arg("uci"),
               "Return True if the UCI move is a capture (EP counts as capture).")

          .def("gives_double_attack", &backend::Board::gives_double_attack,
               py::arg("uci"), py::arg("include_king") = false,
               "Return True if making UCI move yields a 'double attack': "
               "at least two enemy pieces are simultaneously either hanging or "
               "attacked by a lower-value attacker. The moving piece must not be "
               "hanging/attacked-by-lower at its destination. Set include_king=True "
               "to count enemy king as a target.")

          .def("is_pawn_move", &backend::Board::is_pawn_move, py::arg("uci"),
               "True if the move is made by a pawn.")
          
          .def("would_be_repetition", &backend::Board::would_be_repetition,
               py::arg("uci"), py::arg("count") = 2,
               "True if making this move would create a position with >= count PRIOR "
               "occurrences (same convention as is_repetition(); default 2 = would "
               "create a genuine threefold-repetition draw).")

          .def("side_to_move", &backend::Board::side_to_move,
               "Return 'w' or 'b' for the side to move.")

          .def("white_to_move", &backend::Board::white_to_move,
               "True if white is to move. Prefer this over side_to_move() == 'w'.")

          .def("enpassant_sq", &backend::Board::enpassant_sq,
               "Return the en passant target square like 'e3' or '-'.")

          .def("castling_rights", &backend::Board::castling_rights,
               "Return castling rights string like 'KQkq' or '-'.")

          .def("halfmove_clock", &backend::Board::halfmove_clock,
               "Return the halfmove clock.")

          .def("fullmove_number", &backend::Board::fullmove_number,
               "Return the fullmove number.")

          .def("is_repetition", &backend::Board::is_repetition, py::arg("count") = 2,
               "Return True if this position is a repetition (default: 2 for threefold).")

          .def("count_repetitions", &backend::Board::count_repetitions,
               "Number of prior occurrences of the current position (0=first, "
               "1=twofold, 2=threefold), capped at 3.")

          .def("in_check", &backend::Board::in_check,
               "Return True if the side to move is in check.")

          .def("gives_check", &backend::Board::gives_check, py::arg("uci"),
               "Return True if the given UCI move would give check.")

          .def("gives_checkmate", &backend::Board::gives_checkmate, py::arg("uci"),
               "Return True if the given UCI move immediately delivers checkmate.")
          
          .def("is_game_over", &backend::Board::is_game_over,
               "Return (reason, result) strings for game over status; "
               "('none','none') if the game is not over.")
          .def("is_terminal", &backend::Board::is_terminal, "Return True if the game is over")
          .def("history_size", &backend::Board::history_size)
          .def("game_ply", &backend::Board::game_ply)
          .def("prepare_for_push", &backend::Board::prepare_for_push, py::arg("keep_min"),
               "Drop unreachable position history. Exposed for tests.")
          .def("history_uci",  &backend::Board::history_uci)
          .def("clear_history", &backend::Board::clear_history)

          // allow copy-construct from Python: Board(other_board)
          .def(py::init<const backend::Board&>(),
               "Copy-construct a new board from another Board.")

          // explicit clone()
          .def("clone", &backend::Board::clone,
               "Return a copy of this board (board state and history).")

          // Python's copy.copy(x)
          .def("__copy__", [](const backend::Board& self) {
               return backend::Board(self);  // uses default copy ctor
          })

          // Python's copy.deepcopy(x, memo)
          .def("__deepcopy__", [](const backend::Board& self, py::dict /*memo*/) {
               return backend::Board(self);  // deep == shallow here; Board owns no Py refs
          })

          .def("material_count", &backend::Board::material_count,
               "Return simple material evaluation (White positive, Black negative).")

          .def("piece_count", &backend::Board::piece_count,
               "Return total number of pieces currently on the board.")
          
          .def("mvvlva", &backend::Board::mvvlva, py::arg("uci"),
               "Return MVV-LVA integer score for the given UCI move.")

          .def("san", &backend::Board::san, py::arg("uci"),
               "Convert a UCI string into SAN for this board's current position.")
          
          .def("stacked_planes", &stacked_planes_bitboards,
               py::arg("num_frames")=5,
               "Return (8,8,14*num_frames) uint8 array stacking current + previous positions.\n"
               "Earlier frames are zero if not enough history is available.")

          .def("board_features", [](const backend::Board& b, bool scaled) {
               auto f = backend::board_features(b);
               if (scaled) backend::scale_board_features(f);
               return float_array(f);
          }, py::arg("scaled") = false,
             "STM-POV counts (float32), named by BOARD_FEATURE_NAMES; scaled\n"
             "gives the controller-input form (divided and clipped).")

          .def("encode_64_tokens", &board_to_64_tokens_py,
               "Return a (64,) int16 NumPy array of token ids (STM-made-white canonical).\n"
               "This is the 1D token encoding alternative to stacked_planes and takes no arguments.")

          .def("encode", &encode_py, py::arg("encoding"),
               "The board as one uint8 row: \"xc0h\" (history tokens), \"xc0ha\"\n"
               "(history tokens + attack counts) or \"xc0-bpa\" (bit planes +\n"
               "attack counts).")
          .def("attack_counts", &attack_counts_py,
               "(12, 64) uint8 attack counts, current-STM orientation: us P..K, them P..K.")
          .def("history_tokens", &history_tokens_py, py::arg("K") = 6,
               "Return a (K*64 + K + 3,) int16 array: K frames of 64 slim tokens\n"
               "(frame 0 = current, rest = history, current-STM orientation, bare king,\n"
               "in-band EP, missing frames padded), then per-frame repetition flags 0/1 (K),\n"
               "castling state (0..15), side-to-move (0/1), and raw halfmove clock.")

          .def("lc0_features", &board_lc0_features_py,
               "Return (112, 8, 8) uint8 array of LC0 input features (STM-as-white).\n"
               "8 history frames x 13 planes (12 piece planes + rep flag) + 8 suffix planes.\n"
               "Plane 109 = raw halfmove clock; divide by 99.0 when converting to float32.\n"
               "All other planes are 0 or 1. Call .astype(np.float32) then arr[109] /= 99.0.")

          .def("legal_move_mask", &legal_move_mask_py,
               "Return a flattened uint8 mask (length = 64 * MOVE_TO_WIDTH = 4288). "
               "Index = from*MOVE_TO_WIDTH + to_slot, STM-POV.")

          .def("move_to_labels", &backend::Board::move_to_labels, py::arg("uci"),
               "Return (from_idx, to_idx, piece_idx, promo_idx) using collapsed promo scheme.")
          
          .def("moves_to_labels", &backend::Board::moves_to_labels, py::arg("ucis"),
               "Batch: given a list of UCI moves, return (from[], to[], piece[], promo[]) "
               "with collapsed promo (0=no/queen, 1=N, 2=B, 3=R).")
          
          .def("moves_to_indices", &backend::Board::moves_to_indices, py::arg("ucis"),
               "Given list of UCI moves, return list of int indices (from*64 + to) "
               "in STM-POV order (matching legal_move_mask()).")

          .def("piece_at", &backend::Board::piece_at, py::arg("square_index"))
          .def("piece_type_at", &backend::Board::piece_type_at)
          .def("piece_color_at", &backend::Board::piece_color_at)
          .def("any_queens", &backend::Board::any_queens)
          .def("attackers_u64", &backend::Board::attackers_u64, py::arg("color"), py::arg("square_index"))
          .def("attackers_list", &backend::Board::attackers_list, py::arg("color"), py::arg("square_index"));

     m.def("terminal_value_white_pov",
          [](const backend::Board& b) -> py::object {
               auto v = terminal_value_white_pov(b);
               if (v.has_value()) return py::float_(*v);
               return py::none();
          },
          py::arg("board"));


     py::class_<ChildDetail>(m, "ChildDetail")
          .def_readonly("uci",            &ChildDetail::uci)
          .def_readonly("N",              &ChildDetail::N)
          .def_readonly("Q",              &ChildDetail::Q)
          .def_readonly("Qema",           &ChildDetail::Qema)
          .def_readonly("Qdelta_sign",    &ChildDetail::Qdelta_sign)
          .def_readonly("prior",          &ChildDetail::prior)
          .def_readonly("raw_prior",      &ChildDetail::raw_prior)
          .def_readonly("is_terminal",    &ChildDetail::is_terminal)
          .def_readonly("value",          &ChildDetail::value)
          .def_readonly("win",            &ChildDetail::win)
          .def_readonly("draw",           &ChildDetail::draw)
          .def_readonly("loss",           &ChildDetail::loss)
          .def_readonly("mch",            &ChildDetail::mch)
          .def_readonly("nn_mch",         &ChildDetail::nn_mch)
          .def_readonly("visit_share",    &ChildDetail::visit_share)
          .def_readonly("last_visit",     &ChildDetail::last_visit)
          .def_readonly("boosted_N",      &ChildDetail::boosted_N)
          .def_readonly("n_done",         &ChildDetail::n_done)
          .def_readonly("Q_eff",          &ChildDetail::Q_eff)
          .def_readonly("lo",             &ChildDetail::lo)
          .def_readonly("hi",             &ChildDetail::hi)
          .def_readonly("end_plies",      &ChildDetail::end_plies);

     py::class_<PVItem>(m, "PVItem")
          .def_readonly("uci", &PVItem::uci)
          .def_readonly("visits", &PVItem::visits)
          .def_readonly("P", &PVItem::P)
          .def_readonly("Q", &PVItem::Q)
          .def_readonly("mch", &PVItem::mch);

     
     py::class_<MCTSNode>(m, "MCTSNode")
          .def("__repr__", [](const MCTSNode& n) {
               std::ostringstream oss;
               oss << "<MCTSNode uci="
                    << (n.packed_from_parent ? n.uci_str() : std::string("\"<root>\""))
                    << " N=" << n.visit_count()
                    << " Q=" << n.s->Q()
                    << " expanded=" << (n.is_expanded ? "1" : "0")
                    << ">";
               return oss.str();
          })
          // return int visits (not the atomic object)
          .def_property_readonly("N",      [](const MCTSNode &n) { return n.visit_count(); })
          .def_property_readonly("p_win",  [](const MCTSNode& n){ return n.s->p_win(); })
          .def_property_readonly("p_draw", [](const MCTSNode& n){ return n.s->p_draw(); })
          .def_property_readonly("p_loss", [](const MCTSNode& n){ return n.s->p_loss(); })
          // completed backups: the divisor for p_win / p_draw / p_loss and W
          .def_property_readonly("n_done", [](const MCTSNode& n){ return n.s->n_done(); })
          .def_property_readonly("W",      [](const MCTSNode& n){ return n.s->W(); })
          .def_property_readonly("M",      [](const MCTSNode& n){ return n.s->M_sum; })
          .def_property_readonly("Q",      [](const MCTSNode& n){ return n.s->Q(); })
          .def_property_readonly("mch",    [](const MCTSNode& n){ return n.s->mch_mean(); })
          .def_property_readonly("uci",    [](const MCTSNode& n){ return n.uci_str(); })
          .def_property_readonly("is_expanded", [](const MCTSNode& n){ return n.is_expanded; })
          .def_property_readonly("is_terminal",   [](const MCTSNode& n){ return n.is_terminal; })
          // proven bounds (white-POV) and plies to the end once lo == hi
          .def_property_readonly("lo",        [](const MCTSNode& n){ return int(n.s->lo()); })
          .def_property_readonly("hi",        [](const MCTSNode& n){ return int(n.s->hi()); })
          .def_property_readonly("end_plies", [](const MCTSNode& n){ return int(n.s->end_plies); })
          .def_property_readonly("proof_move", [](const MCTSNode& n){
               return n.proof_move ? backend::Board::uci_from_packed(n.proof_move)
                                   : std::string();
          })
          .def_property_readonly("value", [](const MCTSNode& n){
               const WDL w = n.nn_wdl();
               return py::make_tuple(w.win, w.draw, w.loss);
          })
          .def_property_readonly("nn_wdl_white", [](const MCTSNode& n){
               const WDL w = n.nn_wdl();
               return py::make_tuple(w.win, w.draw, w.loss);
          }, "Raw NN leaf WDL (win,draw,loss), white-POV.")
          .def_property_readonly("nn_wdl_stm", [](const MCTSNode& n){
               const WDL w = n.nn_wdl();
               if (!n.stm_white)
                   return py::make_tuple(w.loss, w.draw, w.win);
               return py::make_tuple(w.win, w.draw, w.loss);
          }, "Raw NN leaf WDL (win,draw,loss), STM-POV (win/loss swapped for black).")
          .def_property_readonly("nn_mch", [](const MCTSNode& n){
               return n.nn_mch_val();
          }, "Raw NN leaf MCH in [-1, 1], white-POV.")
          .def_property_readonly("nn_mch_stm", [](const MCTSNode& n){
               return n.get_stm_pov() * n.nn_mch_val();
          }, "Raw NN leaf MCH in [-1, 1], STM-POV.")
          .def_property_readonly("zobrist", [](const MCTSNode& n){ return n.zobrist; })
          .def_property_readonly("legal_moves", [](const MCTSNode& n){
               std::vector<std::string> moves;
               moves.reserve(n.ordered_children.size());
               for (const auto& ce : n.ordered_children)
                    moves.push_back(backend::Board::uci_from_packed(ce.packed_move));
               return moves;
          })

          .def("get_prior", [](const MCTSNode& n, const std::string& uci){
               for (const auto &ce : n.ordered_children) {
                    if (backend::Board::uci_from_packed(ce.packed_move) == uci)
                         return static_cast<float>(ce.prior);
               }
               return 0.0f;
          }, py::arg("move_uci"))

          .def("priors", [](const MCTSNode& n){
               py::dict out;
               for (const auto &ce : n.ordered_children) {
                    out[py::str(backend::Board::uci_from_packed(ce.packed_move))] =
                         static_cast<float>(ce.prior);
               }
               return out;
          });

     // SearchParams
     {
          py::class_<SearchParams> sp(m, "SearchParams");
          sp.def(py::init([](py::kwargs kw) {
                    return params_merge(SearchParams(), py::none(), kw);
               }), "Defaults, with any keyword args applied.")
            .def("to_dict", &params_to_dict);
#define X(type, name, def) sp.def_readwrite(#name, &SearchParams::name);
          SEARCH_PARAMS(X)
#undef X
#define X(name) sp.def_readonly(#name, &SearchParams::name);
          SEARCH_FLAGS(X)
#undef X
     }

     // MCTSTree
     py::class_<MCTSTree>(m, "MCTSTree")
          .def("__repr__", [](const MCTSTree& t){
               const MCTSNode* r = t.root();
               int    N   = r ? r->visit_count() : 0;
               float  Q   = r ? r->s->Q() : 0.0f;
               size_t kids= r ? r->ordered_children.size() : 0;
               std::string stm = r ? t.root_board().side_to_move() : "?";

               std::ostringstream oss;
               oss << "<MCTSTree epoch=" << t.epoch()
                    << " root_stm=" << stm
                    << " root_N=" << N
                    << " root_Q=" << Q
                    << " children=" << kids
                    << ">";
               return oss.str();
          })
          .def(py::init([](const backend::Board& board, py::object params,
                           py::kwargs kw) {
               return new MCTSTree(board, params_merge(SearchParams(), params, kw));
          }),
               py::arg("board"), py::arg("params") = py::none(),
               "Create MCTSTree. params: dict or SearchParams; keyword args "
               "override it; missing fields take the SearchParams defaults.")

          .def("set_params", [](MCTSTree& t, py::object params, py::kwargs kw) {
               t.apply_params(params_merge(t.params(), params, kw));
          }, py::arg("params") = py::none(),
               "Merge params (dict or SearchParams) and keyword args into the "
               "current params. Unknown names raise KeyError.")
          .def("get_params", [](const MCTSTree& t, py::args names) {
               py::dict all = params_to_dict(t.params());
               if (names.empty()) return all;
               py::dict out;
               for (auto n : names) {
                    const auto k = n.cast<std::string>();
                    if (all.contains(k)) out[k.c_str()] = all[k.c_str()];
                    else out[k.c_str()] = py::none();
               }
               return out;
          }, "Every param and derived *_on_ flag, or just the named ones "
             "(unknown names map to None).")

          .def("sharp_by_depth", &MCTSTree::sharp_by_depth)
          .def("collect_one_leaf", &MCTSTree::collect_one_leaf,
               py::return_value_policy::reference_internal)  // <- ties node lifetime to 'self'
          
          .def("collect_many_leaves", &MCTSTree::collect_many_leaves,
               py::arg("n_new"), py::arg("n_fastpath") = 0,
               "Collect up to n_new fresh leaves, fill the tree's pending queue, and return counts.")
          
          .def("set_leaf_encoding", &MCTSTree::set_leaf_encoding, py::arg("kind"),
               "Row each new leaf's descent writes: LEAF_XC0H (default), LEAF_XC0HA,\n"
               "LEAF_XC0BPA or LEAF_NONE. Only with no leaves pending or in flight.")
          .def_property_readonly("leaf_encoding", &MCTSTree::leaf_encoding)
          .def_property_readonly("leaf_row_width", &MCTSTree::leaf_row_width)

          .def("pending_encoded", [](MCTSTree& t, int nplanes) {
               py::list out;
               std::vector<MCTSNode*> nodes = t.pop_pending_to_inflight();
               for (MCTSNode* n : nodes) {
                    if (!n) continue;
                    uint64_t z   = n->zobrist;
                    py::array_t<uint8_t> planes;
                    t.with_board(n, [&](const backend::Board& bd) {
                         planes = ::stacked_planes_bitboards(bd, nplanes);
                    });
                    out.append(py::make_tuple(z, planes));
               }
               return out;
               }, py::arg("nplanes") =5,"Encode pending leaves: (zobrist, planes).")

          .def("pending_encoded_64_tokens", [](MCTSTree& t) {
               py::list out;
               std::vector<MCTSNode*> nodes = t.pop_pending_to_inflight();
               for (MCTSNode* n : nodes) {
                    if (!n) continue;

                    uint64_t z = 0;
                    py::array_t<int16_t> tokens;
                    // tokens: int16[64] STM-POV (already flips inside board_to_64_tokens)
                    t.with_board(n, [&](const backend::Board& bd) {
                         z = leaf_key(t, n, bd);
                         tokens = board_to_64_tokens_py(bd);
                    });

                    // append (zobrist, tokens64)
                    out.append(py::make_tuple(z, tokens));
               }
               return out;
               }, "Encode pending leaves as [(zobrist, tokens(64,)), ...].\n"
               "tokens: (64,) int16 (STM-made-white canonical token ids). LegalMaskandMap attached to node internally.")
          
          .def("count_pending", [](const MCTSTree& t) {
               return t.pending_nodes_.size();
          }, "Number of nodes currently in pending queue.")

          .def("count_inflight", [](const MCTSTree& t) {
               return t.inflight_nodes_.size();
          }, "Number of nodes currently in inflight queue.")

          .def("count_unresolved", [](const MCTSTree& t) {
               return t.pending_nodes_.size() + t.inflight_nodes_.size();
          }, "Total unresolved nodes (pending + inflight).")

          .def("apply_result",
               [](MCTSTree& t, MCTSNode* node,
                    const std::vector<std::pair<std::string, float>>& move_priors,
                    py::tuple wdl_tuple, bool cache = true, float mch_white_pov = 0.0f) {
                    if (wdl_tuple.size() != 3)
                        throw std::runtime_error("apply_result: wdl must be a 3-tuple (win, draw, loss)");
                    WDL wdl;
                    wdl.win  = wdl_tuple[0].cast<float>();
                    wdl.draw = wdl_tuple[1].cast<float>();
                    wdl.loss = wdl_tuple[2].cast<float>();
                    std::vector<PriorEntry> entries;
                    entries.reserve(move_priors.size());
                    const backend::Board nb = t.board_at(node);
                    for (const auto& p : move_priors)
                        entries.push_back({nb.packed_from_uci(p.first), f16(p.second)});
                    t.apply_result(node, entries, wdl, cache, mch_white_pov);
               },
               py::arg("node"), py::arg("move_priors"), py::arg("wdl_white_pov"),
               py::arg("cache") = true, py::arg("mch_white_pov") = 0.0f)

          .def("emulate_nn_result", [](const MCTSTree& t) {
               auto res = t.emulate_nn_result();
               py::dict out;
               out["value"] = res.value;
               out["mch"] = res.mch;
               out["wdl"] = py::make_tuple(res.wdl.win, res.wdl.draw, res.wdl.loss);
               py::list priors;
               for (const auto& p : res.raw_priors)
                    priors.append(py::make_tuple(p.first, p.second));
               out["raw_priors"] = priors;
               out["mass_on_legal"] = (res.mass_on_legal >= 0.0f)
                    ? py::cast(res.mass_on_legal)
                    : py::none();
               return out;
          }, "Returns {value, wdl (win,draw,loss), raw_priors [(uci, prob),...], mass_on_legal or None}.")

          .def("resolve_inflight", [](MCTSTree &t) {
               t.resolve_inflight();
          }, "Resolve pending (inflight) leaves by consuming raw cache (build priors + apply).")

          .def("add_root_dirichlet_noise", &MCTSTree::add_root_dirichlet_noise,
               py::arg("eps") = 0.25f, py::arg("alpha") = 0.1f)
          
          .def_readonly("pending_nodes_", &MCTSTree::pending_nodes_)

          .def("root_child_visits", &MCTSTree::root_child_visits)
          .def_property_readonly("requeued_after_miss",
               [](const MCTSTree& t){ return t.requeued_after_miss; },
               "Inflight nodes requeued after repeated raw-cache misses.")
          .def("root", [](MCTSTree& t){
               return t.root(); }, py::return_value_policy::reference_internal)
          .def("q_eff", [](const MCTSTree& t, const MCTSNode& n) {
               return n.q_eff(t.contempt_k());
          }, py::arg("node"), "A node of this tree's Q with contempt applied (white-POV).")
          .def("board_at", &MCTSTree::board_at, py::arg("node"),
               "Position at a node of this tree. Its move history is TRIMMED to "
               "what repetition detection and the encoders need, so history_uci() "
               "and history_size() are truncated here. Use game_ply() for ply.")

          .def("search_context_features", [](MCTSTree& t) {
               MCTSNode* r = t.root();
               if (!r || !r->children_have_priors)
                    throw std::runtime_error("search_context_features: root has no priors");
               return float_array(r->search_context_features(t.root_board()));
          }, "Scaled controller input (float32), named NN_FEATURE_NAMES +\n"
             "BOARD_FEATURE_NAMES, read from the root's WDL and children.")

          .def("search_check_in_features", [](MCTSTree& t) {
               return float_array(t.search_check_in_features());
          }, "Controller input for this check-in (float32[64], CHECK_IN_FEATURE_NAMES);\n"
             "advances the per-move leader tracking and visit snapshot.")

          .def("bench_search_check_in_features", &MCTSTree::bench_search_check_in_features,
               py::arg("reps") = 1000,
               "Median ns of one check-in build plus snapshot; tracking unchanged.")

          .def_property_readonly("root_stm", [](const MCTSTree& t){
               const MCTSNode* r = t.root();
               return r ? t.root_board().side_to_move() : std::string("?");
          })
          .def("best", [](const MCTSTree& t){
               auto [mv, n] = t.best();
               return py::make_tuple(mv, n ? n->s->Q() : 0.0f);
          })
          .def("root_child_details", &MCTSTree::root_child_details)
          .def("depth_stats",        &MCTSTree::depth_stats)
          .def("principal_variation", &MCTSTree::principal_variation,
               py::arg("max_len") = 24, py::arg("start_move") = "")
          .def("proven_pv", [](const MCTSTree& self, int max_plies,
                               const std::string& first_move_uci) {
               py::list out;
               for (const auto& st : self.proven_pv(max_plies, first_move_uci)) {
                    py::dict d;
                    d["uci"] = st.uci;
                    d["attacker"] = st.attacker;
                    py::list cm;
                    for (const auto& kv : st.co_mates) {
                         cm.append(py::make_tuple(kv.first, kv.second));
                    }
                    d["co_mates"] = cm;
                    out.append(d);
               }
               return out;
          }, py::arg("max_plies") = 64, py::arg("first_move_uci") = "",
             "Extract the proven-mate PV from root to checkmate walking the "
             "live tree first, then mate_tt and mate_scout fallback.")
          .def("advance_root", &MCTSTree::advance_root, py::arg("move_uci"),
               py::call_guard<py::gil_scoped_acquire>())

          .def("reset_early_stop", &MCTSTree::reset_early_stop)
          .def_property_readonly("es_tripped", &MCTSTree::es_tripped)
          .def_property_readonly("es_stop_reason", &MCTSTree::es_stop_reason)
          .def("select_values", [](const MCTSTree& t) {
               const MCTSNode* r = t.root();
               py::dict d;
               if (!r) return d;
               const float k = t.contempt_k();
               d["root"] = r->select_q(k);
               for (const auto& ce : r->ordered_children)
                    if (ce.body && ce.s.n_done() > 0)
                         d[py::str(backend::Board::uci_from_packed(ce.packed_move))] =
                              ce.s.select_q(k);
               return d;
          }, "PUCT's value term (white-POV: Q + MCH with contempt applied, max +/-2.0) "
             "for the root and each root child with a completed backup. Read-only; for checks.")
          .def("get_scout_stats", [](const MCTSTree& t) {
               const auto& s = t.scout_stats();
               py::dict d;
               d["calls"] = s.calls;
               d["nodes"] = s.nodes;
               d["wins"] = s.wins;
               d["losses"] = s.losses;
               d["depth_sum"] = s.depth_sum;
               d["hit_ply_sum"] = s.hit_ply_sum;
               d["max_hit_ply"] = s.max_hit_ply;
               d["ms"] = s.us / 1000.0;
               return d;
          }, "Mate scout calls, nodes, proofs (wins / losses, STM-POV at the "
             "leaf) and time over this tree's life.")
          .def("cache_priors_stats", &MCTSTree::cache_priors_stats,
               "Cache priors this move: (checkpoints, top writes, clears).")
          .def("get_ctrl_summary", [](const MCTSTree& t) {
               const auto& c = t.ctrl_summary();
               py::dict d;
               d["checkins"] = c.checkins;
               d["ms"] = c.us / 1000.0;
               d["sims_max_start"] = c.sims_max_start;
               d["ext"] = c.ext;
               d["rejected"] = c.rejected ? backend::Board::uci_from_packed(c.rejected) : "";
               d["stab"] = c.stab;
               d["qual"] = c.qual;
               d["ties"] = c.ties;
               py::list rej;
               for (const auto& r : c.rejections)
                    rej.append(py::make_tuple(backend::Board::uci_from_packed(r.leader),
                                              r.stab, r.qual, r.q, r.d));
               d["rejections"] = rej;
               const auto& rb = t.rebuild_track();
               d["rb"] = rb.n;
               d["rb_rejected"] = rb.rejected ? backend::Board::uci_from_packed(rb.rejected)
                                              : "";
               d["rb_sims"] = rb.sims;
               d["policy_writes"] = std::get<1>(t.cache_priors_stats());
               return d;
          }, "This search's controller in brief: check-ins, ms inside check-ins, "
             "sims_max before extensions, ext (extensions used), the first "
             "rejected leader's uci, latest stability and quality, check-ins with "
             "the top two tied on visits, per rejected lock (leader uci, stab, "
             "qual, root STM Q, D), rb (rebuilds this move), the leader the first "
             "rebuild threw away, rb_sims (root visits thrown away) and "
             "policy_writes (cache priors writes this move, every tree).")
          .def("rebuild_root", &MCTSTree::rebuild_root,
               "After a \"rebuild\" stop: drop the tree and restart the move's "
               "search at the same root, controller and all.")
          .def("get_ctrl_record", [](const MCTSTree& t) {
               const auto& rows = t.ctrl_rows();
               const py::ssize_t n = static_cast<py::ssize_t>(rows.size());
               py::array_t<float> feats({n, static_cast<py::ssize_t>(NUM_CHECK_IN_FEATURES)});
               py::array_t<float> probs({n, py::ssize_t{2}});
               py::array_t<int32_t> root_n(n);
               py::array_t<float> root_q(n);
               py::array_t<uint8_t> rule(n);
               py::list leader;
               auto f = feats.mutable_unchecked<2>();
               auto p = probs.mutable_unchecked<2>();
               for (py::ssize_t i = 0; i < n; ++i) {
                    const auto& r = rows[i];
                    for (int j = 0; j < NUM_CHECK_IN_FEATURES; ++j)
                         f(i, j) = r.features[j];
                    p(i, 0) = r.stab;
                    p(i, 1) = r.qual;
                    root_n.mutable_at(i) = r.root_n;
                    root_q.mutable_at(i) = r.root_q;
                    rule.mutable_at(i) = r.rule;
                    leader.append(r.leader ? backend::Board::uci_from_packed(r.leader) : "");
               }
               py::dict d;
               d["context"] = float_array(t.ctrl_context());
               d["features"] = feats.attr("astype")("float16");
               d["probs"] = probs;
               d["root_n"] = root_n;
               d["root_q"] = root_q;
               d["rule"] = rule;
               d["leader"] = leader;
               d["stop_reason"] = t.es_stop_reason();
               return d;
          }, "This search's controller check-ins (ctrl_record): context float32[48], "
             "features float16[T,64], probs float32[T,2] (stability, quality), root_n, "
             "root_q (STM, unscaled), rule (codes in CTRL_RULES), leader uci, stop_reason.")

          .def_property_readonly("epoch", &MCTSTree::epoch);

     py::class_<CollectResults>(m, "CollectResults")
          .def_readonly("count_new", &CollectResults::count_new)
          .def_readonly("count_terminal", &CollectResults::count_terminal)
          .def_readonly("count_proven", &CollectResults::count_proven)
          .def_readonly("count_cached", &CollectResults::count_cached)

          .def_readonly("total_must_visit", &CollectResults::total_must_visit)
          .def_readonly("total_blocked", &CollectResults::total_blocked)

          .def_readonly("total_skipped", &CollectResults::total_skipped)
          .def_readonly("total_pruned", &CollectResults::total_pruned)

          .def_readonly("total_puct", &CollectResults::total_puct)
          .def_readonly("total_penalty", &CollectResults::total_penalty)

          .def_readonly("total_depth", &CollectResults::total_depth)
          .def_readonly("total_sharp", &CollectResults::total_sharp)
          .def_readonly("total_scout", &CollectResults::total_scout)
          .def_readonly("total_scout_found", &CollectResults::total_scout_found)
          .def_readonly("total_scout_us", &CollectResults::total_scout_us)
          .def_readonly("total_scout_nodes", &CollectResults::total_scout_nodes)
          .def_readonly("total_scout_depth", &CollectResults::total_scout_depth)
          .def_readonly("total_scout_hit_ply", &CollectResults::total_scout_hit_ply)
          .def_readonly("max_scout_hit_ply", &CollectResults::max_scout_hit_ply)
          .def("as_tuple", [](const CollectResults& r) {
               return py::make_tuple(
                    r.count_new, r.count_terminal, r.count_proven, r.count_cached,
                    r.total_must_visit, r.total_blocked,
                    r.total_skipped, r.total_pruned,
                    r.total_puct, r.total_penalty,
                    r.total_depth, r.total_sharp,
                    r.total_scout, r.total_scout_found,
                    r.total_scout_us, r.total_scout_nodes,
                    r.total_scout_depth, r.total_scout_hit_ply,
                    r.max_scout_hit_ply);
          }, "All 19 counters as one tuple in struct field order.");


     py::class_<MCTSForest>(m, "MCTSForest")
          .def(py::init<>())
          .def("add_tree", &MCTSForest::add_tree, py::arg("tree"),
               "Register a tree in the forest. Keeps a Python reference alive.")
          .def("pop_tree", &MCTSForest::pop_tree, py::arg("tree"),
               "Unregister a tree by identity.")
          .def("get_all_encoded", &MCTSForest::get_all_encoded,
               "Drain pending from all trees. Returns (keys_np[N] uint64, boards_np[N,64] int16).")
          .def("get_all_lc0_features", &MCTSForest::get_all_lc0_features,
               "Drain pending from all trees. Returns (keys_np[N] uint64, features_np[N,112,8,8] uint8).")
          .def("get_all_history_tokens", &MCTSForest::get_all_history_tokens,
               "Drain pending from all trees. Returns (keys_np[N] uint64, "
               "tokens_np[N, HISTORY_K*65+3] int16), HISTORY_K = 6.")
          .def("get_all_leaf_rows", &MCTSForest::get_all_leaf_rows,
               "Drain pending from all trees as their leaf rows. Returns "
               "(keys_np[N] uint64, rows_np[N, leaf_row_width] uint8).")
          .def("resolve_all_inflight", &MCTSForest::resolve_all_inflight,
               "Call resolve_inflight() on all registered trees.")
          .def("__len__", &MCTSForest::size);

          m.def("raw_cache_bulk_insert", [](py::iterable batch) {
               std::vector<std::tuple<uint64_t, WDL, std::vector<float>, float>> vec;
               // Try to reserve if length is available
               try {
                    py::ssize_t n = py::len(batch);
                    if (n > 0) vec.reserve(static_cast<size_t>(n));
               } catch (...) {}

               auto to_vec = [&](py::handle arr_h) -> std::vector<float> {
                    py::array_t<float> arr = py::array_t<float>::ensure(arr_h);
                    if (!arr) throw std::runtime_error(
                              "raw_cache_bulk_insert: expected array convertible to float32");
                    py::buffer_info info = arr.request();
                    float* data = static_cast<float*>(info.ptr);
                    size_t n = static_cast<size_t>(info.size);
                    return std::vector<float>(data, data + n);
               };

               for (py::handle item_handle : batch) {
                    py::tuple t = py::reinterpret_borrow<py::tuple>(item_handle);
                    if (t.size() != 3 && t.size() != 4) throw std::runtime_error(
                              "raw_cache_bulk_insert: each item must be (key, (win,draw,loss), policy[, mch])");
                    uint64_t key = t[0].cast<uint64_t>();
                    py::tuple wdl_t = py::reinterpret_borrow<py::tuple>(t[1]);
                    if (wdl_t.size() != 3) throw std::runtime_error(
                              "raw_cache_bulk_insert: wdl must be a 3-tuple (win, draw, loss)");
                    WDL wdl;
                    wdl.win  = wdl_t[0].cast<float>();
                    wdl.draw = wdl_t[1].cast<float>();
                    wdl.loss = wdl_t[2].cast<float>();
                    std::vector<float> policy = to_vec(t[2]);
                    if (policy.size() != 1858) throw std::runtime_error(
                              "raw_cache_bulk_insert: policy_vector must have length 1858");
                    float mch = (t.size() == 4) ? t[3].cast<float>() : 0.0f;
                    vec.emplace_back(key, wdl, std::move(policy), mch);
               }

               raw_policy_cache().bulk_insert(std::move(vec));
               });
          
          // Fast batch insert from numpy arrays — zero Python loop.
          // keys:   (B,)      uint64
          // wdl:    (B, 3)    float32, STM-POV softmax probs [win, draw, loss]
          // policy: (B, 1858) float32, raw policy logits (1858 sometimes-legal domain)
          // mch:    optional (B,) float32, STM-POV mate closeness in [-1, 1] (default 0)
          m.def("raw_cache_bulk_insert_np", [](
               py::array_t<uint64_t, py::array::c_style | py::array::forcecast> keys,
               py::array_t<float,    py::array::c_style | py::array::forcecast> wdl_batch,
               py::array_t<float,    py::array::c_style | py::array::forcecast> policy_batch,
               py::object mch_obj
          ) {
               auto k = keys.unchecked<1>();
               auto w = wdl_batch.unchecked<2>();
               auto p = policy_batch.unchecked<2>();

               const size_t B = static_cast<size_t>(k.shape(0));
               if (static_cast<size_t>(w.shape(0)) != B || static_cast<size_t>(p.shape(0)) != B)
                    throw std::runtime_error("raw_cache_bulk_insert_np: batch size mismatch");
               if (w.shape(1) != 3)
                    throw std::runtime_error("raw_cache_bulk_insert_np: wdl must be shape (B, 3)");
               if (p.shape(1) != 1858)
                    throw std::runtime_error("raw_cache_bulk_insert_np: policy must be shape (B, 1858)");

               py::array_t<float, py::array::c_style | py::array::forcecast> mch_arr;
               const float* mch_ptr = nullptr;
               if (!mch_obj.is_none()) {
                    mch_arr = py::array_t<float, py::array::c_style | py::array::forcecast>::ensure(mch_obj);
                    if (!mch_arr || mch_arr.ndim() != 1 || static_cast<size_t>(mch_arr.shape(0)) != B)
                         throw std::runtime_error("raw_cache_bulk_insert_np: mch must be 1D float32 shape (B,)");
                    mch_ptr = mch_arr.data();
               }

               std::vector<std::tuple<uint64_t, WDL, std::vector<float>, float>> vec;
               vec.reserve(B);

               for (size_t i = 0; i < B; ++i) {
                    WDL wdl{ w(i, 0), w(i, 1), w(i, 2) };
                    const float* pol = &p(i, 0);
                    const float mch = mch_ptr ? mch_ptr[i] : 0.0f;
                    vec.emplace_back(k[i], wdl, std::vector<float>(pol, pol + 1858), mch);
               }

               raw_policy_cache().bulk_insert(std::move(vec));
          }, py::arg("keys"), py::arg("wdl"), py::arg("policy"), py::arg("mch") = py::none(),
             "Fast batch insert: keys (B,) uint64, wdl (B,3) float32 STM-POV, "
             "policy (B,1858) float32 logits, optional mch (B,) float32 STM-POV.");

          m.def("raw_cache_clear", []() {raw_policy_cache().clear();}, "Clear raw policy cache.");
          m.def("raw_cache_lookup", [](uint64_t key) -> py::object {
               const RawEntry* re = raw_policy_cache().lookup(key);
               if (!re || !re->has_wdl || !re->has_policy) return py::none();
               py::array_t<float> policy(re->p_policy.size(), re->p_policy.data());
               py::tuple wdl = py::make_tuple(re->wdl.win, re->wdl.draw, re->wdl.loss);
               return py::make_tuple(wdl, policy);
          }, "Look up raw NN outputs by zobrist key. Returns ((win,draw,loss), policy_4288) or None.");
          m.def("raw_cache_stats", []() {
               RawStats s = raw_policy_cache().stats();
               py::dict d;
               d["size"] = s.size;
               d["capacity"] = s.capacity;
               d["evictions"] = s.evictions;
               return d;
          }, "Return raw policy cache stats.");

          m.def("priors_cache_stats", []() {
               CacheStats s = priors_cache_stats();
               py::dict d;
               d["size"] = s.size;
               d["capacity"] = s.capacity;
               d["evictions"] = s.evictions;
               d["queries"] = s.queries;
               d["hits"] = s.hits;
               d["trunc_hits"] = s.trunc_hits;
               d["invariant_fails"] = s.invariant_fails;
               return d;
          });

          m.def("priors_cache_clear", []() { priors_cache_clear(); });
          py::class_<FlatCache>(m, "FlatCache",
               "A standalone FlatCache, for tests; the search uses the process's "
               "priors cache.")
               .def(py::init<size_t, int, bool>(), py::arg("capacity"),
                    py::arg("ways") = 8, py::arg("two_choice") = true)
               .def("insert", [](FlatCache& c, uint64_t key, py::tuple wdl,
                                 const std::vector<uint8_t>& slot_idxs,
                                 const std::vector<float>& raw_priors,
                                 float mch, uint16_t move_sig) {
                    if (slot_idxs.size() != raw_priors.size() || slot_idxs.size() > 255)
                         throw std::invalid_argument("insert: slot_idxs / raw_priors mismatch");
                    c.insert(key, WDL{wdl[0].cast<float>(), wdl[1].cast<float>(),
                                      wdl[2].cast<float>()},
                             mch, move_sig,
                             slot_idxs.data(), raw_priors.data(), static_cast<int>(slot_idxs.size()));
               }, py::arg("key"), py::arg("wdl"), py::arg("slot_idxs"), py::arg("raw_priors"),
                  py::arg("mch") = 0.0f, py::arg("move_sig") = uint16_t{0})
               .def("lookup", [](FlatCache& c, uint64_t key) -> py::object {
                    const FlatEntry* e = c.lookup(key);
                    if (!e) return py::none();
                    const WDL w = e->nn_wdl();
                    py::list slots;
                    for (int j = 0; j < e->n_stored; ++j)
                         slots.append(py::make_tuple(int(e->slot_idx[j]),
                                                     float(e->slot_prior[j])));
                    py::dict d;
                    d["nn_wdl"] = py::make_tuple(w.win, w.draw, w.loss);
                    d["nn_mch"] = e->nn_mch_val();
                    d["move_sig"] = int(e->move_sig);
                    d["n_legal"] = int(e->n_legal);
                    d["tail_mass"] = e->tail_mass();
                    d["slots"] = slots;
                    d["prior_n"] = int(e->prior_n);
                    py::list top;
                    for (int j = 0; j < FLAT_TOP && e->top_idx[j] != FLAT_EMPTY_IDX; ++j)
                         top.append(py::make_tuple(int(e->top_idx[j]), int(e->top_shares[j])));
                    d["top"] = top;
                    py::list raw;
                    for (int j = 0; j < FLAT_TOP; ++j)
                         raw.append(py::make_tuple(int(e->top_idx[j]), int(e->top_shares[j])));
                    d["top_raw"] = raw;
                    return d;
               }, py::arg("key"))
               .def("update_priors", [](FlatCache& c, uint64_t key, uint32_t n,
                                        const std::vector<uint8_t>& move_idxs,
                                        const std::vector<float>& shares) {
                    if (move_idxs.size() != shares.size())
                         throw std::invalid_argument("update_priors: move_idxs / shares mismatch");
                    const BlendResult r = c.update_priors(
                         key, n, move_idxs.data(), shares.data(), static_cast<int>(move_idxs.size()));
                    return r == BlendResult::WRITTEN ? "written"
                         : r == BlendResult::SKIPPED ? "skipped" : "miss";
               }, py::arg("key"), py::arg("n"), py::arg("move_idxs"), py::arg("shares"))
               .def("clear", &FlatCache::clear)
               .def_property_readonly("capacity", &FlatCache::capacity)
               .def_property_readonly("size", &FlatCache::size)
               .def_property_readonly("evictions", &FlatCache::evictions);
          m.def("priors_cache_override", [](uint64_t key) -> py::object {
               const FlatEntry* e = priors_cache().peek(key);
               if (!e) return py::none();
               py::list top;
               for (int j = 0; j < FLAT_TOP && e->top_idx[j] != FLAT_EMPTY_IDX; ++j)
                    top.append(py::make_tuple(int(e->top_idx[j]), int(e->top_shares[j])));
               return py::make_tuple(int(e->prior_n), top);
          }, "Priors cache override by key: (prior_n, [(move_idx, share/255)]), "
             "the list empty when no override is set. None on a miss.");
          m.def("priors_cache_set_override", [](const std::string& fen, uint64_t key,
                                                uint32_t n,
                                                const std::vector<std::string>& ucis,
                                                const std::vector<float>& shares) {
               if (ucis.size() != shares.size())
                    throw std::invalid_argument("moves / shares mismatch");
               backend::Board b(fen);
               chess::Movelist ml;
               chess::movegen::legalmoves(ml, b.raw_board());
               std::vector<uint8_t> idxs;
               idxs.reserve(ucis.size());
               for (const auto& u : ucis) {
                    const uint16_t pm = b.packed_from_uci(u);
                    int found = -1;
                    for (int i = 0; i < static_cast<int>(ml.size()); ++i) {
                         if (ml[i].move() == pm) { found = i; break; }
                    }
                    if (found < 0)
                         throw std::invalid_argument("priors_cache_set_override: illegal move " + u);
                    idxs.push_back(static_cast<uint8_t>(found));
               }
               return priors_cache().update_priors(key, n, idxs.data(), shares.data(),
                                                   static_cast<int>(idxs.size()))
                      == BlendResult::WRITTEN;
          }, "Tests: write a top-moves override (UCI moves of the position at fen) into "
             "the priors cache entry for key.");

          // Struct layout & cache constants (for tests / diagnostics)
          m.attr("FLAT_K")             = FLAT_K;
          m.attr("FLAT_TOP")           = FLAT_TOP;
          m.attr("FLAT_EMPTY_IDX")     = int(FLAT_EMPTY_IDX);
          m.attr("SIZEOF_MCTS_NODE")   = sizeof(MCTSNode);
          m.attr("SIZEOF_FLAT_ENTRY")  = sizeof(FlatEntry);
          m.attr("SIZEOF_CHILD_ENTRY") = sizeof(MCTSNode::ChildEntry);
          m.attr("SIZEOF_NODE_STATS")  = sizeof(NodeStats);

          m.def("mate_tt_stats", []() {
               MateTTStats s = mate_tt_stats();
               py::dict d;
               d["size"] = s.size;
               d["capacity"] = s.capacity;
               d["evictions"] = s.evictions;
               d["queries"] = s.queries;
               d["hits"] = s.hits;
               d["proof_hits"] = s.proof_hits;
               d["disproof_hits"] = s.disproof_hits;
               return d;
          }, "Return MateTT stats.");

          m.def("mate_tt_clear", []() { mate_tt_clear(); }, "Clear the MateTT.");

          m.def("mate_tt_lookup", [](uint64_t key, py::object proof_sig) -> py::object {
               const MateTTEntry* e = proof_sig.is_none()
                    ? mate_tt().lookup_any(key)
                    : mate_tt().lookup(key, proof_sig.cast<uint64_t>());
               if (!e) return py::none();
               py::dict d;
               d["proof_sig"] = uint64_t(e->proof_sig);
               d["lo"] = int(e->lo);
               d["hi"] = int(e->hi);
               d["end_plies"] = int(e->end_plies);
               d["proof_move"] = e->proof_move
                    ? backend::Board::uci_from_packed(e->proof_move) : std::string();
               d["no_atk_plies"] = int(e->no_atk_plies);
               d["no_def_plies"] = int(e->no_def_plies);
               return d;
          }, py::arg("key"), py::arg("proof_sig") = py::none(),
             "Inspect a MateTT entry by key (and optional proof_sig), or None.");

          m.def("mate_scout", [](const backend::Board& b, int nodes, int plies,
                                 int time_us, int side) {
               ScoutLimits lim;
               lim.nodes = nodes;
               lim.plies = plies;
               lim.time_us = time_us;
               lim.side = side;
               const ScoutResult r = mate_scout(b, lim);
               py::dict d;
               d["result"] = r.result;
               d["plies"] = r.plies;
               d["move"] = r.move ? backend::Board::uci_from_packed(r.move) : std::string();
               d["nodes"] = r.nodes;
               d["timed_out"] = r.timed_out;
               d["depth_done"] = r.depth_done;
               return d;
          }, py::arg("board"), py::arg("nodes") = 10000, py::arg("plies") = 5,
             py::arg("time_us") = 0, py::arg("side") = 0,
             "Mate scout on board (see scout.hpp). side: 0 both, +1 STM mates, "
             "-1 STM gets mated. result is STM-POV: +1 mates in plies, -1 gets "
             "mated in plies, 0 no proof; move is the mating move or longest defence.");

          m.def("extract_proven_pv", [](const backend::Board& b, int winner_pov,
                                        int max_plies, const std::string& first_move_uci) {
               uint16_t first_mv = 0;
               if (!first_move_uci.empty()) {
                    const auto tom = b.terminal_or_legal_moves();
                    for (const chess::Move lm : tom.moves) {
                         if (backend::Board::uci_from_packed(lm.move()) == first_move_uci) {
                              first_mv = lm.move();
                              break;
                         }
                    }
               }
               py::list out;
               for (const auto& st : extract_proven_pv(b, winner_pov, first_mv, max_plies, max_plies)) {
                    py::dict d;
                    d["uci"] = st.uci;
                    d["attacker"] = st.attacker;
                    py::list cm;
                    for (const auto& kv : st.co_mates) {
                         cm.append(py::make_tuple(kv.first, kv.second));
                    }
                    d["co_mates"] = cm;
                    out.append(d);
               }
               return out;
          }, py::arg("board"), py::arg("winner_pov"), py::arg("max_plies") = 64,
             py::arg("first_move_uci") = "",
             "Extract a proven-mate PV from board for winner_pov (+1 white, -1 black).");

          m.attr("BOARD_FEATURE_NAMES") = std::vector<std::string>{
               "hmc", "reps", "fullmove", "last_capture",
               "legal", "captures", "checks", "pawn_pushes", "king_moves", "in_check",
               "us_p", "us_n", "us_b", "us_r", "us_q",
               "them_p", "them_n", "them_b", "them_r", "them_q",
               "atk_us", "atk_them", "atk_both", "hanging_us", "hanging_them",
               "attacked_mat_us", "attacked_mat_them",
               "defended_mat_us", "defended_mat_them",
               "king_ring_us", "king_ring_them",
               "pawn_depth_us", "pawn_depth_them", "passed_us", "passed_them",
               "pawn_tension"};

          {
               std::vector<std::string> names{"checkin", "root_w", "root_d", "root_l"};
               const char* slot[] = {"share", "recency_share", "since_checkin", "q", "qema",
                                     "d", "qds", "raw_prior", "prior_rank", "is_check",
                                     "is_capture"};
               for (int s = 1; s <= 4; ++s) {
                    const std::string pre = "s" + std::to_string(s) + "_";
                    if (s > 2) names.push_back(pre + "exists");
                    for (const char* f : slot) names.push_back(pre + f);
               }
               for (const char* f : {"lead_run", "lead_q_gap2", "lead_q_gap_best",
                                     "lead_q_qema", "lead_contenders", "lead_qema_gap_best",
                                     "lead_visit_gap", "lead_changes", "lead_unique",
                                     "visit_entropy", "eff_visited", "visited_frac",
                                     "top3_share", "kl_visits_prior"})
                    names.push_back(f);
               m.attr("CHECK_IN_FEATURE_NAMES") = names;
          }

          m.attr("NN_FEATURE_NAMES") = std::vector<std::string>{
               "w", "d", "l", "settled", "eff_moves", "policy_entropy",
               "prior_1", "prior_2", "prior_3", "prior_4", "prior_5", "tactical_mass"};

          m.def("search_context_features_for", [](const backend::Board& b,
                                        std::array<float, 3> wdl_white_pov,
                                        const std::map<std::string, float>& raw_priors) {
               std::vector<std::pair<uint16_t, float>> priors;
               for (const auto& [uci, p] : raw_priors)
                    priors.emplace_back(b.packed_from_uci(uci), p);
               const WDL wdl{wdl_white_pov[0], wdl_white_pov[1], wdl_white_pov[2]};
               return float_array(make_expanded_node(b, wdl, priors).node->search_context_features(b));
          }, py::arg("board"), py::arg("wdl_white_pov"), py::arg("raw_priors"),
             "search_context_features of a root expanded with these {uci: raw prior}.");

          m.attr("LEAF_XC0H") = static_cast<int>(backend::ENC_XC0H);
          m.attr("LEAF_XC0HA") = static_cast<int>(backend::ENC_XC0HA);
          m.attr("LEAF_XC0BPA") = static_cast<int>(backend::ENC_XC0BPA);
          m.attr("LEAF_NONE") = static_cast<int>(backend::ENC_NONE);
          m.attr("XC0HA_WIDTH") = backend::XC0HA_WIDTH;
          m.attr("XC0BPA_WIDTH") = backend::XC0BPA_WIDTH;
          m.attr("CTRL_FEATURE_VERSION") = std::string(CTRL_FEATURE_VERSION);
          m.attr("CTRL_CHECK_EVERY") = CTRL_CHECK_EVERY;
          m.attr("CTRL_RULES") = std::map<int, std::string>{
               {MCTSTree::CTRL_RULE_NONE, "none"}, {MCTSTree::CTRL_RULE_CTRL, "ctrl"},
               {MCTSTree::CTRL_RULE_LOCK, "lock"}, {MCTSTree::CTRL_RULE_EXTEND, "extend"},
               {MCTSTree::CTRL_RULE_REBUILD, "rebuild"}};
          m.def("_load_search_controller", &load_controller,
               py::arg("init_path"), py::arg("step_path"), py::arg("cache_rows"),
               py::arg("two_head"), py::arg("columns"),
               "Load the exported init / step graphs; use "
               "pyfastchess.load_search_controller, which checks meta.json first.");
          m.def("search_controller_loaded", []() { return controller_model() != nullptr; });
          m.def("controller_run", [](py::array_t<float, py::array::c_style | py::array::forcecast> context,
                                     py::array_t<float, py::array::c_style | py::array::forcecast> checkins) {
               const ControllerModel* model = controller_model();
               if (!model) throw std::runtime_error("no search controller loaded");
               const auto& cols = controller_columns();
               const py::ssize_t width = checkins.ndim() == 2 ? checkins.shape(1) : -1;
               const bool picked = width == static_cast<py::ssize_t>(cols.size());
               if (context.size() != NUM_SEARCH_CONTEXT_FEATURES ||
                   (width != NUM_CHECK_IN_FEATURES && !picked))
                    throw std::invalid_argument(
                         "expected context (48,) and checkins (T, 64) or (T, model columns)");
               ControllerState state;
               state.init(*model, context.data());
               const py::ssize_t t = checkins.shape(0);
               py::array_t<float> out({t, py::ssize_t{2}});
               auto o = out.mutable_unchecked<2>();
               CheckInFeatures full{};
               for (py::ssize_t i = 0; i < t; ++i) {
                    const float* row = checkins.data(i, 0);
                    if (width != NUM_CHECK_IN_FEATURES) {
                         for (size_t j = 0; j < cols.size(); ++j) full[cols[j]] = row[j];
                         row = full.data();
                    }
                    const auto pr = state.step(*model, row);
                    o(i, 0) = pr[0];
                    o(i, 1) = pr[1];
               }
               return out;
          }, py::arg("context"), py::arg("checkins"),
             "Head probabilities (T, 2) for one search's check-ins, stepped through the "
             "cached graphs exactly as a tree does; for parity tests. checkins are the "
             "full layout (T, 64) or the model's own columns.");

          m.def("bench_search_context_features", &bench_search_context_features,
               py::arg("boards"), py::arg("reps") = 200,
               "Median ns per root for each stage, timed in C++.");

          m.def("build_sometimes_legal_mask", []() {
               auto v = backend::build_sometimes_legal_mask();
               py::array_t<uint8_t> arr(static_cast<py::ssize_t>(v.size()));
               std::memcpy(arr.mutable_data(), v.data(), v.size());
               return arr;
          }, "Return a flat uint8 numpy array (length 4288) where 1 = sometimes-legal "
             "in STM-POV policy space. Geometry matches legal_move_mask() index formula.");
}
