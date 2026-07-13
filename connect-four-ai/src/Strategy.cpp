#include <unistd.h>
#include <iostream>
#include <climits>
#include <vector>
#include <algorithm>
#include <numeric>
#include "Point.h"
#include "Strategy.h"
#include "Judge.h"

using namespace std;

const int PLAYER = 1;
const int AI = 2;

bool isValid(int x, int y, const int* top, int M, int N, int noX, int noY) {
    return y >= 0 && y < N && top[y] > 0 && x == top[y] - 1 && !(x == noX && y == noY);
}

int evaluate(const int* board, int M, int N, int noX, int noY) {
    int score = 0;
    int dx[4] = {0, 1, 1, 1};
    int dy[4] = {1, 0, 1, -1};

    auto get = [&](int x, int y) -> int {
        if (x < 0 || x >= M || y < 0 || y >= N || (x == noX && y == noY)) return -1;
        return board[x * N + y];
    };

    for (int x = 0; x < M; ++x) {
        for (int y = 0; y < N; ++y) {
            int p = get(x, y);
            if (p <= 0) continue;
            for (int d = 0; d < 4; ++d) {
                int count = 1, empty = 0;
                for (int k = 1; k < 4; ++k) {
                    int nx = x + k * dx[d];
                    int ny = y + k * dy[d];
                    int val = get(nx, ny);
                    if (val == p) ++count;
                    else if (val == 0) ++empty;
                    else break;
                }
                int base = (p == AI ? 1 : -1);
                if (count == 4) score += base * 100000;
                else if (count == 3 && empty > 0) score += base * 8000;
                else if (count == 2 && empty > 1) score += base * 500;
                else if (count == 1 && empty >= 2) score += base * 50;
            }
            if (p == AI && abs(y - N / 2) <= N / 4) score += 10;
            else if (p == PLAYER && abs(y - N / 2) <= N / 4) score -= 10;
        }
    }
    return score;
}

int alphaBeta(int* board, int* top, int M, int N, int depth, int alpha, int beta, bool isAi, Point& bestMove, int noX, int noY) {
    if (depth == 0) return evaluate(board, M, N, noX, noY);

    int** board2D = new int*[M];
    for (int i = 0; i < M; ++i)
        board2D[i] = &board[i * N];

    vector<int> colOrder(N);
    iota(colOrder.begin(), colOrder.end(), 0);
    sort(colOrder.begin(), colOrder.end(), [=](int a, int b) {
        return abs(a - N / 2) < abs(b - N / 2);
    });

    if (isAi) {
        int maxEval = INT_MIN;
        for (int y : colOrder) {
            if (top[y] <= 0) continue;
            int x = top[y] - 1;
            if (!isValid(x, y, top, M, N, noX, noY)) continue;

            board[x * N + y] = AI;
            top[y]--;

            if (machineWin(x, y, M, N, board2D)) {
                top[y]++;
                board[x * N + y] = 0;
                bestMove.x = x;
                bestMove.y = y;
                delete[] board2D;
                return 10000000;
            }

            Point temp(0, 0);
            int eval = alphaBeta(board, top, M, N, depth - 1, alpha, beta, false, temp, noX, noY);
            top[y]++;
            board[x * N + y] = 0;

            if (eval > maxEval) {
                maxEval = eval;
                bestMove.x = x;
                bestMove.y = y;
            }
            alpha = max(alpha, eval);
            if (beta <= alpha) break;
        }
        delete[] board2D;
        return maxEval;
    } else {
        int minEval = INT_MAX;
        for (int y : colOrder) {
            if (top[y] <= 0) continue;
            int x = top[y] - 1;
            if (!isValid(x, y, top, M, N, noX, noY)) continue;

            board[x * N + y] = PLAYER;
            top[y]--;

            if (userWin(x, y, M, N, board2D)) {
                top[y]++;
                board[x * N + y] = 0;
                delete[] board2D;
                return -10000000;
            }

            Point temp(0, 0);
            int eval = alphaBeta(board, top, M, N, depth - 1, alpha, beta, true, temp, noX, noY);
            top[y]++;
            board[x * N + y] = 0;

            minEval = min(minEval, eval);
            beta = min(beta, eval);
            if (beta <= alpha) break;
        }
        delete[] board2D;
        return minEval;
    }
}

extern "C" Point* getPoint(const int M, const int N, const int* top, const int* _board,
                           const int lastX, const int lastY, const int noX, const int noY) {
    int* board = new int[M * N];
    for (int i = 0; i < M * N; ++i) {
        board[i] = _board[i];
    }

    int depth = (M * N >= 120 ? 5 : (M * N >= 100 ? 6 : 7));
    Point* result = new Point(-1, -1);
    alphaBeta(board, const_cast<int*>(top), M, N, depth, INT_MIN, INT_MAX, true, *result, noX, noY);

    if (result->x < 0 || result->y < 0 || !isValid(result->x, result->y, top, M, N, noX, noY)) {
        for (int y = 0; y < N; ++y) {
            int x = top[y] - 1;
            if (isValid(x, y, top, M, N, noX, noY)) {
                result->x = x;
                result->y = y;
                break;
            }
        }
    }

    delete[] board;
    return result;
}

extern "C" void clearPoint(Point* p) {
    delete p;
}

