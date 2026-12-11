#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <filesystem>
#include "json.hpp"
#include <clocale>
#include <windows.h>
#include <curl/curl.h>
#include <random>
#include <chrono>

using namespace std;
using json = nlohmann::json;
namespace fs = std::filesystem;

struct CardResult {
    bool is_valid = false;
    int filled_required = 0;
    int filled_optional = 0;
};

// --- PROMPTS (Оставляем на русском для нейросети) ---

string build_naive_prompt(const string& text) {
    return "Выдели метаданные из текста научной статьи:\n" + text;
}

string build_schema_prompt(const string& text) {
    return R"(Ты — эксперт по извлечению метаданных из научных статей. 
Верни ответ строго в формате JSON по следующей схеме:
{
  "title": "string",
  "authors": ["string"],
  "affiliations": ["string"],
  "abstract": "string",
  "keywords": ["string"],
  "year": "integer | null",
  "venue": "string | null",
  "doi": "string | null"
}
Обязательные поля: title, authors, affiliations, abstract, keywords.
Если поле отсутствует в тексте, верни null. Не пиши ничего кроме JSON.
Текст статьи:
)" + text;
}

string build_few_shot_prompt(const string& text) {
    return R"(Ты — эксперт по извлечению метаданных. 
Вот примеры того, как нужно отвечать:
Пример 1: 
Текст: "Название: ИИ. Автор: Иван. Организация: МГУ. Аннотация: Текст. Ключевые слова: ИИ. Год: 2023. Журнал: Наука."
Ответ: {"title": "ИИ", "authors": ["Иван"], "affiliations": ["МГУ"], "abstract": "Текст", "keywords": ["ИИ"], "year": 2023, "venue": "Наука", "doi": null}

Пример 2:
Текст: "Название: Код. Автор: Петр. Организация: КубГУ. Аннотация: Текст. Ключевые слова: Код. Год: 2024. Журнал: Вестник."
Ответ: {"title": "Код", "authors": ["Петр"], "affiliations": ["КубГУ"], "abstract": "Текст", "keywords": ["Код"], "year": 2024, "venue": "Вестник", "doi": null}

Теперь извлеки метаданные из этого текста и верни строго JSON без лишнего текста:
)" + text;
}

string build_cot_prompt(const string& text) {
    return R"(Ты — эксперт по извлечению метаданных. Действуй по шагам:
1. Найди в тексте название статьи.
2. Найди всех авторов.
3. Найди их организации (аффилиации).
4. Найди ключевые слова.
5. Собери всё в один JSON-объект со строгой структурой:
{"title": "string", "authors": ["string"], "affiliations": ["string"], "abstract": "string", "keywords": ["string"], "year": "integer|null", "venue": "string|null", "doi": "string|null"}

Текст статьи:
)" + text + "\nОтвет:";
}

// --- VALIDATION AND PARSING ---

bool parse_json(const string& answer, json& out) {
    size_t start = answer.find('{');
    size_t end = answer.rfind('}');
    if (start == string::npos || end == string::npos || end <= start) return false;
    string json_str = answer.substr(start, end - start + 1);
    try {
        out = json::parse(json_str);
        return true;
    } catch (...) {
        return false;
    }
}

CardResult validate_card(const json& obj) {
    CardResult result;
    result.is_valid = true;
    vector<string> required = {"title", "authors", "affiliations", "abstract", "keywords"};
    for (const auto& field : required) {
        if (obj.contains(field) && !obj[field].is_null()) {
            bool isEmptyArray = obj[field].is_array() && obj[field].empty();
            bool isEmptyString = obj[field].is_string() && obj[field].get<string>().empty();
            if (!isEmptyArray && !isEmptyString) result.filled_required++;
            else result.is_valid = false;
        } else result.is_valid = false;
    }
    vector<string> optional = {"year", "venue", "doi"};
    for (const auto& field : optional) {
        if (obj.contains(field) && !obj[field].is_null()) {
            bool isEmptyArray = obj[field].is_array() && obj[field].empty();
            bool isEmptyString = obj[field].is_string() && obj[field].get<string>().empty();
            if (!isEmptyArray && !isEmptyString) result.filled_optional++;
        }
    }
    return result;
}

// --- API CALL ---

static size_t WriteCallback(void* contents, size_t size, size_t nmemb, void* userp) {
    ((std::string*)userp)->append((char*)contents, size * nmemb);
    return size * nmemb;
}

string call_yandex_gpt(const string& prompt, const string& api_key, const string& folder_id) {
    CURL* curl = curl_easy_init();
    if (!curl) return "";
    string readBuffer;
    string url = "https://llm.api.cloud.yandex.net/foundationModels/v1/completion";
    
    json j;
    j["modelUri"] = "gpt://" + folder_id + "/yandexgpt-lite/latest";
    j["completionOptions"] = {{"stream", false}, {"temperature", 0.1}, {"maxTokens", 2000}};
    j["messages"] = json::array({
        {{"role", "user"}, {"text", prompt}}
    });
    
    string json_body = j.dump();

    struct curl_slist* headers = NULL;
    headers = curl_slist_append(headers, "Content-Type: application/json");
    headers = curl_slist_append(headers, ("Authorization: Api-Key " + api_key).c_str());

    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, json_body.c_str());
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, WriteCallback);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &readBuffer);

    CURLcode res = curl_easy_perform(curl);
    curl_easy_cleanup(curl);
    curl_slist_free_all(headers);

    if (res != CURLE_OK) {
        cerr << "[CURL ERROR] " << curl_easy_strerror(res) << endl;
        return "";
    }

    try {
        json response = json::parse(readBuffer);
        if (response.contains("error")) {
            cerr << "[YANDEX ERROR] " << response["error"].dump() << endl;
            return "";
        }
        return response["result"]["alternatives"][0]["message"]["text"].get<string>();
    } catch (const exception& e) {
        cerr << "[RESPONSE PARSING ERROR] " << e.what() << endl;
        cerr << "Raw response: " << readBuffer.substr(0, 200) << "..." << endl;
        return ""; 
    }
}

// Не забудьте добавить эти библиотеки в самый верх файла, если их нет:
// #include <random>
// #include <chrono>

string call_gigachat(const string& prompt, const string& auth_key) {
    CURL* curl = curl_easy_init();
    if (!curl) return "";
    
    // --- Шаг 1: Получаем Access Token ---
    string token_url = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth";
    string token_buffer;
    string scope = "GIGACHAT_API_PERS"; 
    
    // Генерируем правильный RqUID (UUIDv4)
    random_device rd;
    mt19937 gen(rd());
    uniform_int_distribution<> dis(0, 15);
    string hex_chars = "0123456789abcdef";
    string rquid = "";
    for (int i = 0; i < 36; ++i) {
        if (i == 8 || i == 13 || i == 18 || i == 23) rquid += "-";
        else if (i == 14) rquid += "4"; // Версия 4
        else if (i == 19) rquid += hex_chars[8 + (dis(gen) % 4)]; // Вариант
        else rquid += hex_chars[dis(gen)];
    }

    struct curl_slist* headers = NULL;
    headers = curl_slist_append(headers, "Content-Type: application/x-www-form-urlencoded");
    headers = curl_slist_append(headers, "Accept: application/json");
    headers = curl_slist_append(headers, ("RqUID: " + rquid).c_str());
    headers = curl_slist_append(headers, ("Authorization: Basic " + auth_key).c_str());

    string post_fields = "scope=" + scope;

    curl_easy_setopt(curl, CURLOPT_URL, token_url.c_str());
    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, post_fields.c_str());
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, WriteCallback);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &token_buffer);
    
    // Отключаем проверку SSL (нужно для GigaChat)
    curl_easy_setopt(curl, CURLOPT_SSL_VERIFYPEER, 0L);
    curl_easy_setopt(curl, CURLOPT_SSL_VERIFYHOST, 0L);

    CURLcode res = curl_easy_perform(curl);
    curl_slist_free_all(headers);

    if (res != CURLE_OK) {
        cerr << "[GIGACHAT TOKEN CURL ERROR] " << curl_easy_strerror(res) << endl;
        curl_easy_cleanup(curl);
        return "";
    }

    string access_token;
    try {
        json token_resp = json::parse(token_buffer);
        if (token_resp.contains("access_token")) {
            access_token = token_resp["access_token"].get<string>();
        } else {
            cerr << "[GIGACHAT TOKEN ERROR] " << token_buffer << endl;
            curl_easy_cleanup(curl);
            return "";
        }
    } catch (...) {
        cerr << "[GIGACHAT TOKEN PARSE ERROR] Raw: " << token_buffer << endl;
        curl_easy_cleanup(curl);
        return "";
    }

    // --- Шаг 2: Делаем запрос к API ---
    string api_url = "https://api.giga.chat/v1/chat/completions";
    string readBuffer;

    json j;
    j["model"] = "GigaChat-2"; 
    j["messages"] = json::array({
        {{"role", "user"}, {"content", prompt}}
    });
    j["temperature"] = 0.1;
    j["max_tokens"] = 2000;

    string json_body = j.dump();

    headers = NULL;
    headers = curl_slist_append(headers, "Content-Type: application/json");
    headers = curl_slist_append(headers, ("Authorization: Bearer " + access_token).c_str());

    curl_easy_setopt(curl, CURLOPT_URL, api_url.c_str());
    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, json_body.c_str());
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, WriteCallback);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &readBuffer);
    curl_easy_setopt(curl, CURLOPT_SSL_VERIFYPEER, 0L);
    curl_easy_setopt(curl, CURLOPT_SSL_VERIFYHOST, 0L);

    res = curl_easy_perform(curl);
    curl_easy_cleanup(curl);
    curl_slist_free_all(headers);

    if (res != CURLE_OK) {
        cerr << "[GIGACHAT API CURL ERROR] " << curl_easy_strerror(res) << endl;
        return "";
    }

    try {
        json response = json::parse(readBuffer);
        if (response.contains("error")) {
            cerr << "[GIGACHAT API ERROR] " << response["error"].dump() << endl;
            return "";
        }
        return response["choices"][0]["message"]["content"].get<string>();
    } catch (const exception& e) {
        cerr << "[GIGACHAT PARSING ERROR] " << e.what() << endl;
        cerr << "Raw: " << readBuffer.substr(0, 300) << endl;
        return "";
    }
}

// --- MAIN ---

int main() {
    // Теперь мы не используем русский язык в консоли, 
    // поэтому setlocale и SetConsoleOutputCP нам не нужны. 
    // Консоль будет чисто английской.

    string YANDEX_API_KEY = "YOUR_YANDEX_API_KEY";
    string YANDEX_FOLDER_ID = "YOUR_YANDEX_FOLDER_ID";
    string GIGACHAT_AUTH_KEY = "YOUR_GIGACHAT_AUTH_KEY";

    string data_path = "../data/";
    vector<string> prompt_types = {"naive", "schema", "few_shot", "cot"};
    
    int total_files = 0;
    int valid_files = 0;

    cout << "--- Starting experiment with YandexGPT ---" << endl;

    try {
        for (const auto& entry : fs::directory_iterator(data_path)) {
            if (entry.path().extension() == ".txt") {
                string filename = entry.path().filename().string();
                ifstream file(entry.path());
                string text((istreambuf_iterator<char>(file)), istreambuf_iterator<char>());
                if (text.empty()) continue;

                                for (const auto& ptype : prompt_types) {
                    string prompt;
                    if (ptype == "naive") prompt = build_naive_prompt(text);
                    else if (ptype == "schema") prompt = build_schema_prompt(text);
                    else if (ptype == "few_shot") prompt = build_few_shot_prompt(text);
                    else if (ptype == "cot") prompt = build_cot_prompt(text);

                    // --- YANDEX ---
                    cout << "Sending to Yandex: " << filename << " [" << ptype << "]..." << endl;
                    string answer_yandex = call_yandex_gpt(prompt, YANDEX_API_KEY, YANDEX_FOLDER_ID);
                    
                    string out_yandex = "../results/yandex_" + ptype + "_" + filename;
                    ofstream out_y(out_yandex);
                    out_y << answer_yandex;
                    out_y.close();

                    json parsed_y;
                    if (parse_json(answer_yandex, parsed_y)) {
                        CardResult res = validate_card(parsed_y);
                        total_files++;
                        if (res.is_valid) valid_files++;
                        cout << "  Yandex Result: Valid: " << (res.is_valid ? "Yes" : "No") 
                             << " | Required: " << res.filled_required << "/5" << endl;
                    } else {
                        cout << "  Yandex JSON parsing error" << endl;
                    }

                    // --- GIGACHAT ---
                    cout << "Sending to GigaChat: " << filename << " [" << ptype << "]..." << endl;
                    string answer_giga = call_gigachat(prompt, GIGACHAT_AUTH_KEY);
                    
                    string out_giga = "../results/gigachat_" + ptype + "_" + filename;
                    ofstream out_g(out_giga);
                    out_g << answer_giga;
                    out_g.close();

                    json parsed_g;
                    if (parse_json(answer_giga, parsed_g)) {
                        CardResult res = validate_card(parsed_g);
                        total_files++;
                        if (res.is_valid) valid_files++;
                        cout << "  GigaChat Result: Valid: " << (res.is_valid ? "Yes" : "No") 
                             << " | Required: " << res.filled_required << "/5" << endl;
                    } else {
                        cout << "  GigaChat JSON parsing error" << endl;
                    }
                }
            }
        }
        cout << "\n--- RESULTS ---" << endl;
        cout << "Total requests: " << total_files << " | Valid: " << valid_files << endl;
    } catch (const exception& e) {
        cerr << "Error: " << e.what() << endl;
    }

    return 0;
}