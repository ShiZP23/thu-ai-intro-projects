#include <iostream>
#include <fstream>
#include <unordered_map>
#include <vector>
#include <string>
#include <dirent.h>
#include <sstream>
#include <algorithm>
#include <iconv.h>
#include <errno.h>
#include <cstring>
#include "include/json.hpp"
#include <unordered_set>
#include <sys/stat.h>

using json = nlohmann::json;

// 定义拼音信息结构体
struct PinyinInfo {
    std::vector<std::string> words;  // 候选汉字列表
    std::vector<int> counts;         // 对应汉字的出现次数
};

// 全局数据结构
std::unordered_map<std::string, PinyinInfo> pinyin_to_hanzi;
std::unordered_multimap<std::string, std::string> hanzi_to_pinyin;
std::unordered_set<std::string> valid_hanzi_set;

// 编码转换函数
std::string gbk_to_utf8(const std::string& gbk_str) {
    iconv_t cd = iconv_open("UTF-8//TRANSLIT", "GBK//TRANSLIT");
    if (cd == (iconv_t)-1) {
        std::cerr << "iconv_open failed: " << strerror(errno) << std::endl;
        return "";
    }

    size_t in_bytes = gbk_str.size();
    const char* in_buf = gbk_str.data();
    
    // 分配足够大的输出缓冲区
    size_t out_bytes = in_bytes * 4;
    std::string utf8_str(out_bytes, '\0');
    char* out_buf = &utf8_str[0];
    
    size_t result = iconv(cd, const_cast<char**>(&in_buf), &in_bytes, &out_buf, &out_bytes);
    if (result == (size_t)-1) {
        std::cerr << "iconv failed: " << strerror(errno) << std::endl;
        iconv_close(cd);
        return "";
    }
    
    iconv_close(cd);
    utf8_str.resize(utf8_str.size() - out_bytes); // 调整字符串大小以匹配实际转换后的长度
    return utf8_str;
}

// 辅助函数：检查是否为目录
bool is_directory(const std::string& path) {
    struct stat statbuf;
    if (stat(path.c_str(), &statbuf) != 0) return false;
    return S_ISDIR(statbuf.st_mode);
}

// 生成字音表
void generate_word2pinyin(const std::string& input_path, const std::string& output_path) {
    // 读取GBK文件内容
    std::ifstream in(input_path, std::ios::binary);
    if (!in) {
        std::cerr << "Error opening pinyin table file: " << input_path << std::endl;
        exit(1);
    }

    // 读取原始GBK字节流
    std::string gbk_content((std::istreambuf_iterator<char>(in)), 
                std::istreambuf_iterator<char>());
    in.close();

    // 转换为UTF-8编码
    std::string utf8_content = gbk_to_utf8(gbk_content);
    if (utf8_content.empty()) {
        std::cerr << "Failed to convert GBK pinyin table to UTF-8" << std::endl;
        exit(1);
    }

    // 准备输出流 (强制UTF-8编码)
    std::ofstream out(output_path, std::ios::binary);
    if (!out) {
        std::cerr << "Error creating output file: " << output_path << std::endl;
        exit(1);
    }

    // 添加UTF-8 BOM头
    const unsigned char bom[] = { 0xEF, 0xBB, 0xBF };
    out.write(reinterpret_cast<const char*>(bom), sizeof(bom));

    // 处理转换后的UTF-8内容
    std::istringstream iss(utf8_content);
    std::string line;
    while (std::getline(iss, line)) {
        std::istringstream line_stream(line);
        std::string pinyin, hanzi;
        
        if (!(line_stream >> pinyin)) continue;  // 跳过空行

        // 处理每个汉字
        while (line_stream >> hanzi) {
            // 更新映射关系
            hanzi_to_pinyin.insert({hanzi, pinyin});
            
            // 自动初始化拼音条目
            auto& pinyin_info = pinyin_to_hanzi[pinyin];
            if (std::find(pinyin_info.words.begin(), pinyin_info.words.end(), hanzi) 
                == pinyin_info.words.end()) {
                pinyin_info.words.push_back(hanzi);
                pinyin_info.counts.push_back(0);
            }

            // 输出UTF-8编码的映射
            out << hanzi << " " << pinyin << "\n";
        }
    }
}


// 处理单个语料文件
void process_single_file(const std::string& file_path) {
    std::ifstream file(file_path, std::ios::binary);
    if (!file) {
        std::cerr << "Error opening corpus file: " << file_path << std::endl;
        return;
    }

    // 读取并转换GBK内容为UTF-8
    std::string gbk_content((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    file.close();
    std::string utf8_content = gbk_to_utf8(gbk_content);
    if (utf8_content.empty()) {
        std::cerr << "Failed to convert file: " << file_path << std::endl;
        return;
    }

    // 去除BOM头
    if (utf8_content.compare(0, 3, "\xEF\xBB\xBF") == 0) {
        utf8_content = utf8_content.substr(3);
    }

    // 逐行处理JSON
    std::istringstream content_stream(utf8_content);
    std::string line;
    while (std::getline(content_stream, line)) {
        if (line.empty()) continue;

        try {
            json j = json::parse(line);
            std::string text = j.value("title", "") + " " + j.value("html", "");

            // 提取汉字序列
            std::vector<std::string> hanzi_sequence;
            for (size_t i = 0; i < text.size();) {
                unsigned char uc = static_cast<unsigned char>(text[i]);
                size_t char_len = (uc & 0xF8) == 0xF0 ? 4 : (uc & 0xF0) == 0xE0 ? 3 : (uc & 0xE0) == 0xC0 ? 2 : 1;
                if (i + char_len > text.size()) break;

                std::string character = text.substr(i, char_len);
                hanzi_sequence.push_back(character);
                i += char_len;
            }

            // 更新词频统计
            for (size_t i = 0; i < hanzi_sequence.size(); ++i) {
                const std::string& curr_hanzi = hanzi_sequence[i];
                // 一元模型统计
                for (auto [it, end] = hanzi_to_pinyin.equal_range(curr_hanzi); it != end; ++it) {
                    const std::string& pinyin = it->second;
                    auto& info = pinyin_to_hanzi[pinyin];
                    auto word_it = std::find(info.words.begin(), info.words.end(), curr_hanzi);
                    if (word_it != info.words.end()) {
                        size_t index = std::distance(info.words.begin(), word_it);
                        info.counts[index]++;
                    } else {
                        std::cerr << "Error: Hanzi " << curr_hanzi << " not found in pinyin mapping for " << pinyin << std::endl;
                    }
                }
            

                // 二元模型统计
                if (i > 0) {
                    const std::string& prev_hanzi = hanzi_sequence[i - 1];
                    for (auto [prev_it, prev_end] = hanzi_to_pinyin.equal_range(prev_hanzi); prev_it != prev_end; ++prev_it) {
                        for (auto [curr_it, curr_end] = hanzi_to_pinyin.equal_range(curr_hanzi); curr_it != curr_end; ++curr_it) {
                            std::string bigram_key = prev_it->second + " " + curr_it->second;
                            std::string hanzi_pair = prev_hanzi + " " + curr_hanzi;

                            auto& bi_info = pinyin_to_hanzi[bigram_key];
                            auto pair_it = std::find(bi_info.words.begin(), bi_info.words.end(), hanzi_pair);
                            if (pair_it != bi_info.words.end()) {
                                bi_info.counts[std::distance(bi_info.words.begin(), pair_it)]++;
                            } else {
                                bi_info.words.push_back(hanzi_pair);
                                bi_info.counts.push_back(1);
                            }
                        }
                    }
                }
            }
        } catch (const json::exception& e) {
            std::cerr << "JSON parse error in file " << file_path << ": " << e.what() << std::endl;
        }
    }
}

// 遍历语料目录处理所有文件
void process_corpus_directory(const std::string& dir_path) {
    if (!is_directory(dir_path)) {
        std::cerr << "Not a directory: " << dir_path << std::endl;
        return;
    }

    DIR* dir = opendir(dir_path.c_str());
    if (!dir) {
        std::cerr << "Error opening directory: " << dir_path << std::endl;
        return;
    }

    struct dirent* entry;
    size_t file_count = 0;
    while ((entry = readdir(dir)) != nullptr) {
        // 跳过特殊目录
        if (strcmp(entry->d_name, ".") == 0 || strcmp(entry->d_name, "..") == 0) {
            continue;
        }

        std::string file_path = dir_path + "/" + entry->d_name;
        if (entry->d_type == DT_REG) { // 常规文件
            process_single_file(file_path);
            file_count++;
        }
    }
    closedir(dir);
}

// 保存词频表
void save_freq_tables(const std::string& uni_path, const std::string& bi_path) {
    json uni_json, bi_json;
    // 一元模型
    for (const auto& [pinyin, info] : pinyin_to_hanzi) {
        if (pinyin.find(' ') == std::string::npos && !info.words.empty()) {
            uni_json[pinyin] = {
                {"words", info.words},
                {"counts", info.counts}
            };
        }
    }

    // 二元模型
    for (const auto& [pinyin_pair, info] : pinyin_to_hanzi) {
        if (pinyin_pair.find(' ') != std::string::npos && !info.words.empty()) {
            bi_json[pinyin_pair] = {
                {"words", info.words},
                {"counts", info.counts}
            };
        }
    }

    // 写入文件
    std::ofstream uni_file(uni_path);
    if (!uni_file) {
        std::cerr << "Error opening unigram output file" << std::endl;
        return;
    }
    uni_file << uni_json.dump(4);
    uni_file.close();

    std::ofstream bi_file(bi_path);
    if (!bi_file) {
        std::cerr << "Error opening bigram output file" << std::endl;
        return;
    }
    bi_file << bi_json.dump(4);
    bi_file.close();
}

int main() {
    const std::string base_dir = "data/";
    const std::string corpus_dir = "corpus/sina_news_gbk/";
    
    // 2. 生成字音映射表
    generate_word2pinyin(base_dir + "拼音汉字表.txt", base_dir + "word2pinyin.txt");
    
    // 3. 处理语料库
    process_corpus_directory(corpus_dir);
    
    // 4. 保存词频表
    save_freq_tables(base_dir + "1_word.txt", base_dir + "2_word.txt");

    return 0;
}