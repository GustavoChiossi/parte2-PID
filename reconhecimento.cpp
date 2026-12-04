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

// espécies reconhecidas, o indice é a classe da rede
const int N_ESPECIES = 6;
const char* NOMES_ESPECIES[N_ESPECIES] = {"Folhado", "Araca", "Quaresmeira", "Pessegueiro", "Coleus", "Uva do mato"};
const char* NOMES_ASCII[N_ESPECIES] = {"FOLHADO", "ARACA", "QUARESMEIRA", "PESSEGUEIRO", "COLEUS", "UVA DO MATO"}; // nomes escritos sobre as folhas

// folha rotulada usada no treino
struct Amostra {
    string arquivo;
    int indice = 0;
    int especie = -1;
    int grupo = -1; // folha fisica, -1 = desconhecido
    vector<double> descritor;
};

// resultado do reconhecimento de uma imagem
struct Reconhecimento {
    ResultadoAnalise analise;
    vector<vector<double>> descritores;
    vector<int> especies;
    vector<double> confianca;
};

// deixa o nome apenas com letras e digitos minusculos para comparação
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

// nome da espécie -> indice, -1 se não existir
int indiceEspecie(const string& nome) {
    string alvo = normalizarNome(nome);
    for (int i = 0; i < N_ESPECIES; i++) {
        if (normalizarNome(NOMES_ESPECIES[i]) == alvo) {
            return i;
        }
    }
    return -1;
}

// verdadeiro se o texto tem so digitos
static bool soDigitos(const string& texto) {
    return !texto.empty() && texto.find_first_not_of("0123456789") == string::npos;
}

// treino

// le o csv de rotulos e calcula os descritores das folhas rotuladas
vector<Amostra> carregarAmostras(const string& csv, const string& diretorio, int limiar) {
    vector<Amostra> amostras;
    ifstream entrada(csv);
    if (!entrada) {
        cout << "Nao foi possivel abrir " << csv << endl;
        return amostras;
    }

    map<string, vector<pair<int, int>>> por_arquivo; // arquivo -> (indice, especie)
    map<string, map<int, int>> grupo_por_folha; // arquivo -> (indice -> grupo)
    vector<string> ordem; // arquivos na ordem do CSV
    // guarda espécie e grupo de cada linha do csv
    string linha;
    while (getline(entrada, linha)) {
        if (!linha.empty() && linha.back() == '\r') {
            linha.pop_back();
        }
        if (linha.empty() || linha[0] == '#') {
            continue;
        }
        // aceita ';' ou ',' como separador
        replace(linha.begin(), linha.end(), ',', ';');
        stringstream leitor(linha);
        string arquivo, indice, especie, grupo_texto;
        getline(leitor, arquivo, ';');
        getline(leitor, indice, ';');
        getline(leitor, especie, ';');
        getline(leitor, grupo_texto, ';'); // quarta coluna, numero do grupo
        int grupo = -1;
        if (soDigitos(grupo_texto)) {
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
        int numero_folha = atoi(indice.c_str());
        por_arquivo[arquivo].push_back({numero_folha, indice_especie});
        grupo_por_folha[arquivo][numero_folha] = grupo;
    }

    // segmenta cada foto uma vez e pega as folhas rotuladas
    for (const string& arquivo : ordem) {
        ImagemRGB imagem;
        if (!abrirImagem(diretorio + "/" + arquivo, imagem)) {
            cout << "Erro abertura imagem " << diretorio << "/" << arquivo << endl;
            continue;
        }
        ResultadoAnalise analise = analisarImagem(imagem, limiar, true);
        CorFundo fundo = estimarFundo(imagem, analise.folhas);

        for (auto& par : por_arquivo[arquivo]) {
            // o indice começa em 1
            if (par.first < 1 || par.first > (int)analise.folhas.size()) {
                cout << "Aviso: " << arquivo << " so tem " << analise.folhas.size() << " folhas, indice " << par.first << " ignorado" << endl;
                continue;
            }
            // monta a amostra com os descritores da folha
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

// resume a matriz de confusão, uma linha por espécie
static void imprimirConfusao(vector<vector<int>>& matriz) {
    for (int real = 0; real < N_ESPECIES; real++) {
        int total = 0;
        for (int previsto = 0; previsto < N_ESPECIES; previsto++) {
            total += matriz[real][previsto];
        }
        // espécie sem amostras
        if (!total) {
            continue;
        }

        // acertos ficam na diagonal
        int acertos = matriz[real][real];
        string fracao = to_string(acertos) + "/" + to_string(total);
        cout << "  " << left << setw(12) << NOMES_ASCII[real] << right << setw(7) << fracao << " (" << fixed << setprecision(1) << setw(5) << 100.0 * acertos / total << "%)";

        // lista os erros da espécie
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
