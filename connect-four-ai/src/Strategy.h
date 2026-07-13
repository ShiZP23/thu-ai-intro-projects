
/********************************************************
*   Strategy.h : 策略接口文件                *
*********************************************************/

#ifndef STRATEGY_H_
#define STRATEGY_H_

#include "Point.h"

extern "C" Point* getPoint(const int M, const int N, const int* top, const int* _board,
                           const int lastX, const int lastY, const int noX, const int noY);

extern "C" void clearPoint(Point* p);

// 辅助函数声明
int evaluate(const int* board, int M, int N, int noX, int noY);
int alphaBeta(int* board, int* top, int M, int N, int depth, int alpha, int beta, bool isAi, Point& bestMove, int noX, int noY);
bool isValid(int x, int y, const int* top, int M, int N, int noX, int noY);

#endif