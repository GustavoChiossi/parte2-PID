// rna.cpp
// Rede neural (MLP com uma camada oculta) que recebe os 25 descritores de uma folha e devolve
// a probabilidade de cada espécie. São treinadas várias redes (comitê) e a resposta final é a
// média delas. Também grava e lê o modelo treinado (modelo_rna.txt).
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace std;

// hiperparâmetros
const int RNA_OCULTOS = 16;
const int RNA_REDES = 5;              // tamanho do comitê
const int RNA_EPOCAS = 600;
const double RNA_TAXA = 0.01;         // taxa de aprendizado inicial
const double RNA_QUEDA_TAXA = 0.9;    // a taxa cai linearmente até (1 - 0.9) = 10% do valor inicial
const double RNA_DECAIMENTO = 0.002;  // regularização L2
const double RNA_RUIDO = 0.15;        // desvio do ruído nas entradas padronizadas

// Adam (otimizador que ajusta o passo de cada parâmetro individualmente)
const double ADAM_BETA1 = 0.9;
const double ADAM_BETA2 = 0.999;
const double ADAM_EPSILON = 1e-8;

// grupos desconhecidos (grupo < 0) recebem uma chave única a partir deste valor
const long CHAVE_GRUPO_DESCONHECIDO = 1000000L;

// dimensões da rede: N = entradas (descritores), H = neurônios ocultos, C = classes (espécies)
const int RNA_N = N_DESC;
const int RNA_H = RNA_OCULTOS;
const int RNA_C = N_ESPECIES;

// parâmetros de uma rede, num vetor só: W1[H*N] | b1[H] | W2[C*H] | b2[C]
// (W = pesos, b = vieses; RNA_B1, RNA_W2 e RNA_B2 são onde cada parte começa)
const int RNA_B1 = RNA_H * RNA_N;
const int RNA_W2 = RNA_B1 + RNA_H;
const int RNA_B2 = RNA_W2 + RNA_C * RNA_H;
const int RNA_P = RNA_B2 + RNA_C;

// posição de cada parâmetro no vetor
static inline int idxW1(int j, int k) { return j * RNA_N + k; }          // entrada k -> oculto j
static inline int idxB1(int j) { return RNA_B1 + j; }                    // viés do oculto j
static inline int idxW2(int c, int j) { return RNA_W2 + c * RNA_H + j; } // oculto j -> saída c
static inline int idxB2(int c) { return RNA_B2 + c; }                    // viés da saída c

// uma rede = seu vetor de parâmetros
struct Rede {
    vector<double> p;
};

// modelo completo: padronização dos descritores + redes do comitê
struct ModeloRNA {
    bool valido = false;
    vector<double> media, desvio;
    vector<Rede> redes;
};

// propagação: x[N] -> oculta[H] (camada oculta) e pr[C] (probabilidades)
static void propagar(const Rede& r, const double* x, double* oculta, double* pr) {
    const double* p = r.p.data();

    // camada oculta: soma ponderada das entradas + viés, passando pela tanh
    for (int j = 0; j < RNA_H; j++) {
        double s = p[idxB1(j)];
        for (int k = 0; k < RNA_N; k++) {
            s += p[idxW1(j, k)] * x[k];
        }
        oculta[j] = tanh(s);
    }

    // camada de saída: um valor (logit) por espécie
    double maior = -1e300;
    for (int c = 0; c < RNA_C; c++) {
        double s = p[idxB2(c)];
        for (int j = 0; j < RNA_H; j++) {
            s += p[idxW2(c, j)] * oculta[j];
        }
        pr[c] = s;
        maior = max(maior, s);
    }

    // softmax (subtrai o maior logit para não estourar o exp)
    double soma = 0;
    for (int c = 0; c < RNA_C; c++) {
        pr[c] = exp(pr[c] - maior);
        soma += pr[c];
    }
    for (int c = 0; c < RNA_C; c++) {
        pr[c] /= soma;
    }
}

// == treino

// pesos iniciais aleatórios (gaussiana dividida pela raiz do nº de entradas da camada); vieses em 0
template <typename Gerador>
static Rede inicializarRede(Gerador& gerador) {
    normal_distribution<double> gauss(0.0, 1.0);
    Rede rede;
    rede.p.assign(RNA_P, 0.0);
    for (int i = 0; i < RNA_B1; i++) {
        rede.p[i] = gauss(gerador) / sqrt((double)RNA_N);
    }
    for (int i = RNA_W2; i < RNA_B2; i++) {
        rede.p[i] = gauss(gerador) / sqrt((double)RNA_H);
    }
    return rede;
}

// retropropagação de uma amostra; soma o gradiente da entropia cruzada ponderada em g
static void acumularGradiente(const Rede& rede, const double* x, const double* oculta, const double* pr,
                              int classe, double peso, double somaPeso, vector<double>& g) {
    // gradiente em relação aos logits: (probabilidade - alvo), ponderado pelo peso da amostra
    double deltaSaida[RNA_C];
    for (int c = 0; c < RNA_C; c++) {
        double alvo = 0.0;
        if (c == classe) {
            alvo = 1.0;
        }
        deltaSaida[c] = (pr[c] - alvo) * peso / somaPeso;
    }

    // camada de saída
    for (int c = 0; c < RNA_C; c++) {
        g[idxB2(c)] += deltaSaida[c];
        for (int j = 0; j < RNA_H; j++) {
            g[idxW2(c, j)] += deltaSaida[c] * oculta[j];
        }
    }

    // camada oculta: erro que volta de cada neurônio oculto (derivada da tanh: 1 - h^2)
    for (int j = 0; j < RNA_H; j++) {
        double erroOculto = 0;
        for (int c = 0; c < RNA_C; c++) {
            erroOculto += deltaSaida[c] * rede.p[idxW2(c, j)];
        }
        double deltaOculto = erroOculto * (1.0 - oculta[j] * oculta[j]);
        g[idxB1(j)] += deltaOculto;
        for (int k = 0; k < RNA_N; k++) {
            g[idxW1(j, k)] += deltaOculto * x[k];
        }
    }
}

// L2 nos pesos (não nos vieses): puxa os pesos para perto de zero e evita sobreajuste
static void somarDecaimentoL2(const Rede& rede, vector<double>& g) {
    for (int i = 0; i < RNA_B1; i++) {
        g[i] += RNA_DECAIMENTO * rede.p[i];
    }
    for (int i = RNA_W2; i < RNA_B2; i++) {
        g[i] += RNA_DECAIMENTO * rede.p[i];
    }
}

// memória do Adam: m = média móvel do gradiente, v = média móvel do gradiente ao quadrado
struct EstadoAdam {
    vector<double> m, v;
    EstadoAdam() : m(RNA_P, 0.0), v(RNA_P, 0.0) {}
};

// um passo do Adam; a taxa de aprendizado diminui linearmente ao longo das épocas
static void passoAdam(Rede& rede, const vector<double>& g, EstadoAdam& adam, int epoca) {
    double taxa = RNA_TAXA * (1.0 - RNA_QUEDA_TAXA * (double)epoca / RNA_EPOCAS);
    // correção do viés das médias móveis (elas começam em zero)
    double c1 = 1.0 - pow(ADAM_BETA1, epoca);
    double c2 = 1.0 - pow(ADAM_BETA2, epoca);
    for (int i = 0; i < RNA_P; i++) {
        adam.m[i] = ADAM_BETA1 * adam.m[i] + (1 - ADAM_BETA1) * g[i];
        adam.v[i] = ADAM_BETA2 * adam.v[i] + (1 - ADAM_BETA2) * g[i] * g[i];
        rede.p[i] -= taxa * (adam.m[i] / c1) / (sqrt(adam.v[i] / c2) + ADAM_EPSILON);
    }
}

// treina uma rede com as amostras já padronizadas (X), suas classes (y) e pesos
// a cada época soma o gradiente de todas as amostras e dá um único passo
static Rede treinarRede(const vector<vector<double>>& X, const vector<int>& y, const vector<double>& peso, unsigned semente) {
    int n = (int)X.size();
    mt19937 gerador(semente);
    normal_distribution<double> gauss(0.0, 1.0);

    Rede rede = inicializarRede(gerador);

    double somaPeso = 0;
    for (int i = 0; i < n; i++) {
        somaPeso += peso[i];
    }

    vector<double> g(RNA_P);
    EstadoAdam adam;
    double x[RNA_N];
    double oculta[RNA_H];
    double pr[RNA_C];

    for (int epoca = 1; epoca <= RNA_EPOCAS; epoca++) {
        fill(g.begin(), g.end(), 0.0);

        for (int i = 0; i < n; i++) {
            // ruído gaussiano nas entradas: a rede vê versões levemente diferentes de cada folha
            for (int k = 0; k < RNA_N; k++) {
                x[k] = X[i][k] + RNA_RUIDO * gauss(gerador);
            }
            propagar(rede, x, oculta, pr);
            acumularGradiente(rede, x, oculta, pr, y[i], peso[i], somaPeso, g);
        }

        somarDecaimentoL2(rede, g);
        passoAdam(rede, g, adam, epoca);
    }
    return rede;
}

// pesos das amostras: 1 / (tamanho do grupo) / (grupos da espécie).
// grupo < 0 (desconhecido) conta como um grupo de uma amostra só.
// Assim cada folha física pesa o mesmo (não importa em quantas fotos aparece)
// e cada espécie pesa o mesmo no total.
static vector<double> pesosPorGrupo(const vector<Amostra>& amostras) {
    int n = (int)amostras.size();

    vector<long> chave(n);
    map<long, int> tamanho;
    for (int i = 0; i < n; i++) {
        if (amostras[i].grupo >= 0) {
            chave[i] = amostras[i].grupo;
        } else {
            chave[i] = CHAVE_GRUPO_DESCONHECIDO + i;
        }
        tamanho[chave[i]]++;
    }

    vector<set<long>> gruposDaEspecie(N_ESPECIES);
    for (int i = 0; i < n; i++) {
        gruposDaEspecie[amostras[i].especie].insert(chave[i]);
    }

    vector<double> peso(n);
    for (int i = 0; i < n; i++) {
        peso[i] = 1.0 / tamanho[chave[i]] / (double)gruposDaEspecie[amostras[i].especie].size();
    }
    return peso;
}

// == padronização

// média e desvio de cada descritor (para deixar todos na mesma escala)
static void calcularPadronizacao(const vector<Amostra>& amostras, ModeloRNA& modelo) {
    int n = (int)amostras.size();
    modelo.media.assign(N_DESC, 0.0);
    modelo.desvio.assign(N_DESC, 0.0);
    for (int k = 0; k < N_DESC; k++) {
        for (int i = 0; i < n; i++) {
            modelo.media[k] += amostras[i].d[k];
        }
        modelo.media[k] /= n;

        for (int i = 0; i < n; i++) {
            double dif = amostras[i].d[k] - modelo.media[k];
            modelo.desvio[k] += dif * dif;
        }
        modelo.desvio[k] = sqrt(modelo.desvio[k] / n) + 1e-9;  // + 1e-9 evita divisão por zero
    }
}

// descritor[N] -> saida[N] padronizada (média 0, desvio 1)
static void padronizar(const ModeloRNA& modelo, const double* descritor, double* saida) {
    for (int k = 0; k < RNA_N; k++) {
        saida[k] = (descritor[k] - modelo.media[k]) / modelo.desvio[k];
    }
}

// == interface

// treina o comitê completo; a semente fixa torna o treino reproduzível
ModeloRNA treinarRNA(const vector<Amostra>& amostras, unsigned semente = 1) {
    ModeloRNA modelo;
    int n = (int)amostras.size();
    if (n < 2) {
        return modelo;
    }

    calcularPadronizacao(amostras, modelo);

    vector<vector<double>> X(n, vector<double>(N_DESC));
    vector<int> y(n);
    for (int i = 0; i < n; i++) {
        padronizar(modelo, &amostras[i].d[0], X[i].data());
        y[i] = amostras[i].especie;
    }
    vector<double> peso = pesosPorGrupo(amostras);

    // cada rede do comitê começa de uma semente diferente
    for (int r = 0; r < RNA_REDES; r++) {
        modelo.redes.push_back(treinarRede(X, y, peso, semente * 1000 + r));
    }
    modelo.valido = true;
    return modelo;
}

// média das probabilidades das redes do comitê
vector<double> probabilidadesRNA(const ModeloRNA& modelo, const vector<double>& descritor) {
    vector<double> media(RNA_C, 0.0);
    double x[RNA_N];
    double oculta[RNA_H];
    double pr[RNA_C];

    padronizar(modelo, &descritor[0], x);
    for (const Rede& r : modelo.redes) {
        propagar(r, x, oculta, pr);
        for (int c = 0; c < RNA_C; c++) {
            media[c] += pr[c] / modelo.redes.size();
        }
    }
    return media;
}

// espécie prevista; confianca = probabilidade da espécie vencedora
int classificarRNA(const ModeloRNA& modelo, const vector<double>& descritor, double* confianca = nullptr) {
    if (!modelo.valido) {
        return -1;
    }
    vector<double> prob = probabilidadesRNA(modelo, descritor);
    int melhor = (int)(max_element(prob.begin(), prob.end()) - prob.begin());
    if (confianca) {
        *confianca = prob[melhor];
    }
    return melhor;
}

// == arquivo

// escreve os valores separados por espaço
static void escreverValores(ostream& arquivo, const vector<double>& valores) {
    for (double v : valores) {
        arquivo << " " << v;
    }
}

// lê n valores para o vetor destino
static void lerValores(istream& arquivo, double* destino, int n) {
    for (int i = 0; i < n; i++) {
        arquivo >> destino[i];
    }
}

// grava o modelo em texto: cabeçalho, média, desvio e uma linha "rede" por rede do comitê
bool salvarRNA(const ModeloRNA& modelo, const string& caminho) {
    ofstream arquivo(caminho);
    if (!arquivo) {
        return false;
    }

    arquivo << setprecision(12);
    arquivo << "MODELO_RNA 1\nN " << RNA_N << " H " << RNA_H << " C " << RNA_C << " redes " << modelo.redes.size() << "\nmedia";
    escreverValores(arquivo, modelo.media);
    arquivo << "\ndesvio";
    escreverValores(arquivo, modelo.desvio);
    arquivo << "\n";
    for (const Rede& r : modelo.redes) {
        arquivo << "rede";
        escreverValores(arquivo, r.p);
        arquivo << "\n";
    }
    return true;
}

// lê o modelo gravado por salvarRNA; fica inválido se o arquivo não existir
// ou se as dimensões não baterem com as do programa
ModeloRNA carregarRNA(const string& caminho) {
    ModeloRNA modelo;
    ifstream arquivo(caminho);
    if (!arquivo) {
        return modelo;
    }

    // cabeçalho: MODELO_RNA <versão> N <n> H <h> C <c> redes <nr>
    string cab, ver, rN, rH, rC, rR;
    int nEntradas = 0, nOcultos = 0, nClasses = 0, nRedes = 0;
    arquivo >> cab >> ver >> rN >> nEntradas >> rH >> nOcultos >> rC >> nClasses >> rR >> nRedes;
    if (cab != "MODELO_RNA" || nEntradas != RNA_N || nOcultos != RNA_H || nClasses != RNA_C || nRedes <= 0) {
        return modelo;
    }

    modelo.media.assign(N_DESC, 0.0);
    modelo.desvio.assign(N_DESC, 1.0);
    string rotulo;
    while (arquivo >> rotulo) {
        if (rotulo == "media") {
            lerValores(arquivo, modelo.media.data(), N_DESC);
        } else if (rotulo == "desvio") {
            lerValores(arquivo, modelo.desvio.data(), N_DESC);
        } else if (rotulo == "rede") {
            Rede r;
            r.p.assign(RNA_P, 0.0);
            lerValores(arquivo, r.p.data(), RNA_P);
            modelo.redes.push_back(r);
        }
    }
    modelo.valido = ((int)modelo.redes.size() == nRedes);
    return modelo;
}
