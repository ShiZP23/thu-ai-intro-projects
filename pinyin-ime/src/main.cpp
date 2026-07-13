#include <iostream>
#include <fstream>
#include <unordered_map>
#include <vector>
#include <string>
#include <cmath>
#include <limits>
#include <algorithm>
#include "include/json.hpp"

using json = nlohmann::json;
using namespace std;

unordered_map<string, vector<string>> pinyin_dict;
unordered_map<string, unordered_map<string, double>> bigram;
unordered_map<string, unordered_map<string, double>> unigram_by_pinyin;
unordered_map<string, double> unigram;

void load_pinyin_dict(const string &filename) {
    ifstream file(filename);
    if (!file) {
        cerr << "无法打开 " << filename << endl;
        exit(1);
    }
    string hanzi, pinyin;
    while (file >> hanzi >> pinyin) {
        pinyin_dict[pinyin].push_back(hanzi);
    }
    file.close();
}

void load_unigram_model(const string &filename) {
    ifstream file(filename);
    if (!file) {
        cerr << "无法打开 " << filename << endl;
        exit(1);
    }
    json data;
    file >> data;

    for (json::iterator it = data.begin(); it != data.end(); ++it) {
        string pinyin = it.key();
        vector<string> words = it.value()["words"];
        vector<int> counts = it.value()["counts"];
        int total = 0;
        for (int count : counts) total += count;
        if (total == 0) continue;

        for (size_t i = 0; i < words.size(); ++i) {
            string word = words[i];
            double prob = static_cast<double>(counts[i]) / total;
            unigram_by_pinyin[pinyin][word] = log(prob);
        }
    }

    unordered_map<string, int> total_counts;
    int total_global_count = 0;

    for (auto &[pinyin, value] : data.items()) {
        vector<string> words = value["words"];
        vector<int> counts = value["counts"];
        for (size_t i = 0; i < words.size(); ++i) {
            string word = words[i];
            int count = counts[i];
            total_counts[word] += count;
            total_global_count += count;
        }
    }

    for (auto &[word, count] : total_counts) {
        unigram[word] = log(static_cast<double>(count) / total_global_count);
    }
}

void load_bigram_model(const string &filename) {
    ifstream file(filename);
    if (!file) {
        cerr << "无法打开 " << filename << endl;
        exit(1);
    }
    json data;
    file >> data;

    unordered_map<string, unordered_map<string, int>> bigram_counts;
    unordered_map<string, int> prev_total_counts;

    for (json::iterator it = data.begin(); it != data.end(); ++it) {
        string key = it.key();
        vector<string> words = it.value()["words"];
        vector<int> counts = it.value()["counts"];

        for (size_t i = 0; i < words.size(); ++i) {
            string bigram_word = words[i];
            int count = counts[i];
            size_t space_pos = bigram_word.find(' ');
            if (space_pos == string::npos) {
                cerr << "错误的bigram格式: " << bigram_word << endl;
                continue;
            }
            string prev = bigram_word.substr(0, space_pos);
            string curr = bigram_word.substr(space_pos + 1);
            bigram_counts[prev][curr] += count;
            prev_total_counts[prev] += count;
        }
    }

    for (unordered_map<string, unordered_map<string, int>>::iterator it = bigram_counts.begin(); it != bigram_counts.end(); ++it) {
        string prev = it->first;
        int total = prev_total_counts[prev];
        if (total == 0) continue;

        for (unordered_map<string, int>::iterator jt = it->second.begin(); jt != it->second.end(); ++jt) {
            string curr = jt->first;
            int count = jt->second;
            bigram[prev][curr] = log(static_cast<double>(count) / total);
        }
    }
}

vector<string> viterbi(const vector<string> &pinyin_list) {
    int n = pinyin_list.size();
    vector<unordered_map<string, double>> dp(n);
    vector<unordered_map<string, string>> backtrace(n);

    string first_pinyin = pinyin_list[0];
    for (size_t i = 0; i < pinyin_dict[first_pinyin].size(); ++i) {
        string hanzi = pinyin_dict[first_pinyin][i];
        double log_prob = -numeric_limits<double>::infinity();
        if (unigram_by_pinyin.count(first_pinyin) && unigram_by_pinyin[first_pinyin].count(hanzi)) {
            log_prob = unigram_by_pinyin[first_pinyin][hanzi];
        } else {
            log_prob = -20; 
        }
        dp[0][hanzi] = log_prob;
    }

    for (int i = 1; i < n; ++i) {
        string current_pinyin = pinyin_list[i];
        for (const string& curr_hanzi : pinyin_dict[current_pinyin]) {
            double max_prob = -numeric_limits<double>::infinity();
            string best_prev;
    
            // 计算当前汉字发射概率
            double emission = -20;
            if (unigram_by_pinyin.count(current_pinyin) &&
                unigram_by_pinyin[current_pinyin].count(curr_hanzi)) {
                emission = unigram_by_pinyin[current_pinyin][curr_hanzi] 
                         - unigram[curr_hanzi];
            }
    
            for (auto& item : dp[i - 1]) {
                const string& prev_hanzi = item.first;
                double& prev_prob = item.second;
                // 计算转移概率（带平滑）
                double transfer = (bigram.count(prev_hanzi) && 
                                 bigram[prev_hanzi].count(curr_hanzi))
                                ? bigram[prev_hanzi][curr_hanzi]
                                : log(1e-20); 
                double current_prob = prev_prob + 1.5*transfer + emission;
                if (current_prob > max_prob) {
                    max_prob = current_prob;
                    best_prev = prev_hanzi;
                }
            }
    
            dp[i][curr_hanzi] = max_prob;
            backtrace[i][curr_hanzi] = best_prev;
        }
    }

    vector<string> result;
    string best_last;
    double max_prob = -numeric_limits<double>::infinity();
    for (unordered_map<string, double>::iterator it = dp.back().begin(); it != dp.back().end(); ++it) {
        if (it->second > max_prob) {
            max_prob = it->second;
            best_last = it->first;
        }
    }

    for (int i = n - 1; i >= 0; --i) {
        result.push_back(best_last);
        best_last = backtrace[i][best_last];
    }
    reverse(result.begin(), result.end());
    return result;
}

int main() {
    load_pinyin_dict("data/word2pinyin.txt");
    load_unigram_model("data/1_word.txt");
    load_bigram_model("data/2_word.txt");

    string line;
    while (getline(cin, line)) {
        vector<string> pinyin_list;
        size_t pos = 0, start = 0;
        while ((pos = line.find(' ', start)) != string::npos) {
            pinyin_list.push_back(line.substr(start, pos - start));
            start = pos + 1;
        }
        pinyin_list.push_back(line.substr(start));

        vector<string> result = viterbi(pinyin_list);
        for (const string &s : result) cout << s;
        cout << endl;
    }
    return 0;
}
