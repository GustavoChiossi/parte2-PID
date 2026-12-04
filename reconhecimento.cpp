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

// espécies reconhecidas, o índice no vetor é a classe usada pela rede neural
// os nomes ficam sem acento (ASCII), pois é assim que aparecem nos CSVs e no terminal
const int N_ESPECIES = 6;
const char* NOMES_ESPECIES[N_ESPECIES] = {"Folhado", "Araca", "Quaresmeira", "Pessegueiro", "Coleus", "Uva do mato"};
const char* NOMES_ASCII[N_ESPECIES] = {"FOLHADO", "ARACA", "QUARESMEIRA", "PESSEGUEIRO", "COLEUS", "UVA DO MATO"};  // nomes em maiúsculas escritos sobre as folhas

// uma folha rotulada usada no treino
struct Amostra {
    string arquivo;
    int indice = 0;
    int especie = -1;
    int grupo = -1; // folha fisica (4a coluna do CSV, se for numero); -1 = desconhecido
    vector<double> descritor;
};

// resultado completo de uma imagem (segmentação + descritores + espécie e confiança por folha)
struct Reconhecimento {
    ResultadoAnalise analise;
    vector<vector<double>> descritores;
    vector<int> especies;
    vector<double> confianca;
};

// "Araca", "araca", "ARACA " -> "araca" (mantém só letras e dígitos, em minúsculas)
// usada para comparar nomes de espécies sem depender de maiúsculas ou espaços
static string normalizarNome(const string& texto) {
    string saida;
    for (size_t i = 0; i < texto.size(); i++) {
        unsigned char caractere = (unsigned char)texto[i];
        if (isalnum(caractere)) {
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

    map<string, vector<pair<int, int>>> por_arquivo;   // arquivo -> (indice, especie)
    map<string, map<int, int>> grupo_por_folha;        // arquivo -> (indice -> grupo), -1 se nao informado
    vector<string> ordem;                              // arquivos na ordem em que aparecem no CSV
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
        string arquivo, indice, especie, grupo_texto;
        getline(leitor, arquivo, ';');
        getline(leitor, indice, ';');
        getline(leitor, especie, ';');
        getline(leitor, grupo_texto, ';');   // 4a coluna, numero do grupo; texto (por exemplo "palpite") e ignorado
        int grupo = -1;
        if (!grupo_texto.empty() && all_of(grupo_texto.begin(), grupo_texto.end(), [](unsigned char caractere) { return isdigit(caractere) != 0; })) {
            grupo = atoi(grupo_texto.c_str());
        }
        // linha de cabeçalho
        if (normalizarNome(arquivo) == "arquivo") {
            continue;
        }
        int indice_especie = indiceEspecie(especie);
        if (indice_especie < 0) {
            cout << "Especie desconhecida na linha: " << linha << endl;
            continue;
        }
        if (!por_arquivo.count(arquivo)) {
            ordem.push_back(arquivo);
        }
        por_arquivo[arquivo].push_back({atoi(indice.c_str()), indice_especie});
        grupo_por_folha[arquivo][atoi(indice.c_str())] = grupo;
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

        for (auto& par : por_arquivo[arquivo]) {
            // o índice no CSV começa em 1 (o mesmo número desenhado sobre a folha)
            if (par.first < 1 || par.first > (int)analise.folhas.size()) {
                cout << "Aviso: " << arquivo << " so tem " << analise.folhas.size() << " folhas, indice " << par.first << " ignorado" << endl;
                continue;
            }
            Amostra amostra;
            amostra.arquivo = arquivo;
            amostra.indice = par.first;
            amostra.especie = par.second;
            amostra.grupo = grupo_por_folha[arquivo][par.first];
            amostra.descritor = calcularDescritores(imagem, analise.folhas[par.first - 1], fundo);
            amostras.push_back(amostra);
        }
    }
    return amostras;
}

// resume a matriz de confusão (matriz[real][previsto]) com uma linha por espécie real,
// mostrando acertos / total, porcentagem e as espécies com que ela foi confundida (os zeros são omitidos)
static void imprimirConfusao(vector<vector<int>>& matriz) {
    for (int real = 0; real < N_ESPECIES; real++) {
        int total = 0;
        for (int previsto = 0; previsto < N_ESPECIES; previsto++) {
            total += matriz[real][previsto];
        }
        // espécie sem amostras, não imprime a linha
        if (!total) {
            continue;
        }

        // acertos ficam na diagonal da matriz
        int acertos = matriz[real][real];
        string fracao = to_string(acertos) + "/" + to_string(total);
        cout << "  " << left << setw(12) << NOMES_ASCII[real] << right << setw(7) << fracao << " (" << fixed << setprecision(1) << setw(5) << 100.0 * acertos / total << "%)";

        // erros são o restante da linha, só onde há alguma folha
        bool primeiro_erro = true;
        for (int previsto = 0; previsto < N_ESPECIES; previsto++) {
            if (previsto == real || matriz[real][previsto] == 0) {
                continue;
            }
            if (primeiro_erro) {
                cout << "  errou como: ";
                primeiro_erro = false;
            } else {
                cout << ", ";
            }
            cout << NOMES_ASCII[previsto] << " (" << matriz[real][previsto] << ")";
        }
        cout << endl;
    }
}
