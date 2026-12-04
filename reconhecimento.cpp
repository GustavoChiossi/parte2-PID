// reconhecimento.cpp
// Lista das espécies, estruturas de amostra/resultado e leitura do CSV de rótulos usado
// no treino (cada linha diz a espécie de uma folha de uma foto e a folha física/grupo dela).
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

// espécies reconhecidas: o índice no vetor é a classe usada pela rede neural
const int N_ESPECIES = 6;
const char* NOMES_ESPECIES[N_ESPECIES] = {"Folhado", "Araçá", "Quaresmeira", "Pessegueiro", "Coleus", "Uva do mato"};
const char* NOMES_ASCII[N_ESPECIES] = {"FOLHADO", "ARACA", "QUARESMEIRA", "PESSEGUEIRO", "COLEUS", "UVA DO MATO"};  // para a fonte própria (sem acentos)

// uma folha rotulada usada no treino
struct Amostra {
    string arquivo;
    int indice = 0;
    int especie = -1;
    int grupo = -1; // folha fisica (4a coluna do CSV, se for numero); -1 = desconhecido
    vector<double> d;
};

// resultado completo de uma imagem: segmentação + descritores + espécie e confiança por folha
struct Reconhecimento {
    ResultadoAnalise analise;
    vector<vector<double>> descritores;
    vector<int> especies;
    vector<double> confianca;
};

// "Araçá", "araca", "ARACA " -> "araca" (aceita UTF-8 do ç e do á)
// usada para comparar nomes de espécies sem depender de acentos, maiúsculas ou espaços
static string normalizarNome(const string& texto) {
    string saida;
    for (size_t i = 0; i < texto.size(); i++) {
        unsigned char caractere = (unsigned char)texto[i];
        // 0xC3 é o primeiro byte das letras acentuadas em UTF-8; o byte seguinte diz qual é a letra
        if (caractere == 0xC3 && i + 1 < texto.size()) {
            unsigned char seguinte = (unsigned char)texto[++i];
            if (seguinte == 0xA7 || seguinte == 0x87) {
                saida += 'c';
            } else if (seguinte == 0xA1 || seguinte == 0xA0 || seguinte == 0xA3 || seguinte == 0x81) {
                saida += 'a';
            } else if (seguinte == 0xA9 || seguinte == 0x89) {
                saida += 'e';
            }
        } else if (isalnum(caractere)) {
            saida += (char)tolower(caractere);
        }
    }
    return saida;
}

// nome da espécie -> índice em NOMES_ESPECIES (-1 se não existir)
int indiceEspecie(const string& nome) {
    string alvo = normalizarNome(nome);
    for (int i = 0; i < N_ESPECIES; i++) {
        if (normalizarNome(NOMES_ESPECIES[i]) == alvo) {
            return i;
        }
    }
    return -1;
}

// treino

// lê o CSV "arquivo;indice;especie;grupo" (aceita ';' ou ','; linhas com # ou o cabeçalho são ignoradas),
// segmenta cada foto citada e calcula os descritores das folhas rotuladas
vector<Amostra> carregarAmostras(const string& csv, const string& diretorio, int limiar) {
    vector<Amostra> amostras;
    ifstream entrada(csv);
    if (!entrada) {
        cout << "Nao foi possivel abrir " << csv << endl;
        return amostras;
    }

    map<string, vector<pair<int, int>>> porArquivo;   // arquivo -> (indice, especie)
    map<string, map<int, int>> grupoPorFolha;         // arquivo -> (indice -> grupo), -1 se nao informado
    vector<string> ordem;                             // arquivos na ordem em que aparecem no CSV
    string linha;
    while (getline(entrada, linha)) {
        if (!linha.empty() && linha.back() == '\r') {
            linha.pop_back();
        }
        if (linha.empty() || linha[0] == '#') {
            continue;
        }
        for (char& caractere : linha) {
            if (caractere == ',') {
                caractere = ';';
            }
        }
        stringstream leitor(linha);
        string arquivo, indice, especie, grupoTxt;
        getline(leitor, arquivo, ';');
        getline(leitor, indice, ';');
        getline(leitor, especie, ';');
        getline(leitor, grupoTxt, ';');   // 4a coluna: numero do grupo; texto (ex.: "palpite") e ignorado
        int grupo = -1;
        if (!grupoTxt.empty() && all_of(grupoTxt.begin(), grupoTxt.end(), [](unsigned char caractere) { return isdigit(caractere) != 0; })) {
            grupo = atoi(grupoTxt.c_str());
        }
        // linha de cabeçalho
        if (normalizarNome(arquivo) == "arquivo") {
            continue;
        }
        int e = indiceEspecie(especie);
        if (e < 0) {
            cout << "Especie desconhecida na linha: " << linha << endl;
            continue;
        }
        if (!porArquivo.count(arquivo)) {
            ordem.push_back(arquivo);
        }
        porArquivo[arquivo].push_back({atoi(indice.c_str()), e});
        grupoPorFolha[arquivo][atoi(indice.c_str())] = grupo;
    }

    // cada foto é segmentada uma única vez; depois pega as folhas rotuladas dela
    for (const string& arquivo : ordem) {
        ImagemRGB imagem;
        if (!abrirImagem(diretorio + "/" + arquivo, imagem)) {
            cout << "Erro abertura imagem " << diretorio << "/" << arquivo << endl;
            continue;
        }
        ResultadoAnalise analise = analisarImagem(imagem, limiar, true);
        CorFundo fundo = estimarFundo(imagem, analise.folhas);

        for (auto& par : porArquivo[arquivo]) {
            // o índice no CSV começa em 1 (o mesmo número desenhado sobre a folha)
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

// imprime a matriz de confusão: linha = espécie real, coluna = espécie prevista
static void imprimirConfusao(vector<vector<int>>& m) {
    cout << setw(14) << "real \\ previsto";
    for (int e = 0; e < N_ESPECIES; e++) {
        cout << setw(13) << NOMES_ASCII[e];
    }
    cout << endl;
    for (int real = 0; real < N_ESPECIES; real++) {
        int total = 0;
        for (int previsto = 0; previsto < N_ESPECIES; previsto++) {
            total += m[real][previsto];
        }
        // espécie sem amostras: não imprime a linha
        if (!total) {
            continue;
        }
        cout << setw(14) << NOMES_ASCII[real];
        for (int previsto = 0; previsto < N_ESPECIES; previsto++) {
            cout << setw(13) << m[real][previsto];
        }
        cout << endl;
    }
}
