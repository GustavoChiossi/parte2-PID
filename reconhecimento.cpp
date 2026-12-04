#include <algorithm>
#include <cctype>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using namespace std;

const int N_ESPECIES = 6;
const char* NOMES_ESPECIES[N_ESPECIES] = {"Folhado", "Araçá", "Quaresmeira", "Pessegueiro", "Coleus", "Uva do mato"};
const char* NOMES_ASCII[N_ESPECIES] = {"FOLHADO", "ARACA", "QUARESMEIRA", "PESSEGUEIRO", "COLEUS", "UVA DO MATO"};

struct Amostra {
    string arquivo;
    int indice = 0;
    int especie = -1;
    int grupo = -1; // folha fisica (4a coluna do CSV, se for numero); -1 = desconhecido
    vector<double> d;
};

struct Reconhecimento {
    ResultadoAnalise analise;
    vector<vector<double>> descritores;
    vector<int> especies;
    vector<double> confianca;
};

// "Araçá", "araca", "ARACA " -> "araca" (aceita UTF-8 do ç e do á)
static string normalizarNome(const string& texto) {
    string saida;
    for (size_t i = 0; i < texto.size(); i++) {
        unsigned char ch = (unsigned char)texto[i];
        if (ch == 0xC3 && i + 1 < texto.size()) {
            unsigned char seguinte = (unsigned char)texto[++i];
            if (seguinte == 0xA7 || seguinte == 0x87) saida += 'c';
            else if (seguinte == 0xA1 || seguinte == 0xA0 || seguinte == 0xA3 || seguinte == 0x81) saida += 'a';
            else if (seguinte == 0xA9 || seguinte == 0x89) saida += 'e';
        } else if (isalnum(ch)) {
            saida += (char)tolower(ch);
        }
    }
    return saida;
}

int indiceEspecie(const string& nome) {
    string alvo = normalizarNome(nome);
    for (int i = 0; i < N_ESPECIES; i++) {
        if (normalizarNome(NOMES_ESPECIES[i]) == alvo) return i;
    }
    return -1;
}

// treino

// "arquivo;indice;especie" (aceita ';' ou ','; linhas com # ou o cabeçalho são ignoradas)
vector<Amostra> carregarAmostras(const string& csv, const string& diretorio, int limiar) {
    vector<Amostra> amostras;
    ifstream f(csv);
    if (!f) {
        cout << "Nao foi possivel abrir " << csv << endl;
        return amostras;
    }

    map<string, vector<pair<int, int>>> porArquivo;   // arquivo -> (indice, especie)
    map<string, map<int, int>> grupoPorFolha;         // arquivo -> (indice -> grupo), -1 se nao informado
    vector<string> ordem;
    string linha;
    while (getline(f, linha)) {
        if (!linha.empty() && linha.back() == '\r') linha.pop_back();
        if (linha.empty() || linha[0] == '#') continue;
        for (char& ch : linha) if (ch == ',') ch = ';';
        stringstream ss(linha);
        string arquivo, indice, especie, grupoTxt;
        getline(ss, arquivo, ';');
        getline(ss, indice, ';');
        getline(ss, especie, ';');
        getline(ss, grupoTxt, ';');   // 4a coluna: numero do grupo; texto (ex.: "palpite") e ignorado
        int grupo = -1;
        if (!grupoTxt.empty() && all_of(grupoTxt.begin(), grupoTxt.end(), [](unsigned char ch) { return isdigit(ch) != 0; })) {
            grupo = atoi(grupoTxt.c_str());
        }
        if (normalizarNome(arquivo) == "arquivo") continue;
        int e = indiceEspecie(especie);
        if (e < 0) {
            cout << "Especie desconhecida na linha: " << linha << endl;
            continue;
        }
        if (!porArquivo.count(arquivo)) ordem.push_back(arquivo);
        porArquivo[arquivo].push_back({atoi(indice.c_str()), e});
        grupoPorFolha[arquivo][atoi(indice.c_str())] = grupo;
    }

    for (const string& arquivo : ordem) {
        ImagemRGB imagem;
        if (!abrirImagem(diretorio + "/" + arquivo, imagem)) {
            cout << "Erro abertura imagem " << diretorio << "/" << arquivo << endl;
            continue;
        }
        ResultadoAnalise analise = analisarImagem(imagem, limiar, true);
        CorFundo fundo = estimarFundo(imagem, analise.folhas);

        for (auto& par : porArquivo[arquivo]) {
            if (par.first < 1 || par.first > (int)analise.folhas.size()) {
                cout << "Aviso: " << arquivo << " so tem " << analise.folhas.size() << " folhas, indice " << par.first << " ignorado" << endl;
                continue;
            }
            Amostra a;
            a.arquivo = arquivo;
            a.indice = par.first;
            a.especie = par.second;
            a.grupo = grupoPorFolha[arquivo][par.first];
            a.d = calcularDescritores(imagem, analise.folhas[par.first - 1], fundo);
            amostras.push_back(a);
        }
    }
    return amostras;
}

static void imprimirConfusao(vector<vector<int>>& m) {
    cout << setw(14) << "real \\ previsto";
    for (int e = 0; e < N_ESPECIES; e++) cout << setw(13) << NOMES_ASCII[e];
    cout << endl;
    for (int r = 0; r < N_ESPECIES; r++) {
        int total = 0;
        for (int c = 0; c < N_ESPECIES; c++) total += m[r][c];
        if (!total) continue;
        cout << setw(14) << NOMES_ASCII[r];
        for (int c = 0; c < N_ESPECIES; c++) cout << setw(13) << m[r][c];
        cout << endl;
    }
}
