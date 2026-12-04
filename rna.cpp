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

// Adam
const double ADAM_BETA1 = 0.9;
const double ADAM_BETA2 = 0.999;
const double ADAM_EPSILON = 1e-8;

// grupos desconhecidos (grupo < 0) recebem uma chave única a partir deste valor
const long CHAVE_GRUPO_DESCONHECIDO = 1000000L;

// dimensões da rede
const int RNA_N = N_DESC;
const int RNA_H = RNA_OCULTOS;
const int RNA_C = N_ESPECIES;

// parâmetros de uma rede, num vetor só: W1[H*N] | b1[H] | W2[C*H] | b2[C]
const int RNA_B1 = RNA_H * RNA_N;
const int RNA_W2 = RNA_B1 + RNA_H;
const int RNA_B2 = RNA_W2 + RNA_C * RNA_H;
const int RNA_P = RNA_B2 + RNA_C;

// posição de cada parâmetro no vetor
static inline int idxW1(int j, int k) { return j * RNA_N + k; }          // entrada k -> oculto j
static inline int idxB1(int j) { return RNA_B1 + j; }                    // viés do oculto j
static inline int idxW2(int c, int j) { return RNA_W2 + c * RNA_H + j; } // oculto j -> saída c
static inline int idxB2(int c) { return RNA_B2 + c; }                    // viés da saída c

struct Rede {
    vector<double> p;
};

struct ModeloRNA {
    bool valido = false;
    vector<double> media, desvio;
    vector<Rede> redes;
};

// propagação: x[N] -> h[H] (oculta) e pr[C] (probabilidades)
static void propagar(const Rede& r, const double* x, double* h, double* pr) {
    const double* p = r.p.data();
    for (int j = 0; j < RNA_H; j++) {
        double s = p[idxB1(j)];
        for (int k = 0; k < RNA_N; k++) s += p[idxW1(j, k)] * x[k];
        h[j] = tanh(s);
    }

    double maior = -1e300;
    for (int c = 0; c < RNA_C; c++) {
        double s = p[idxB2(c)];
        for (int j = 0; j < RNA_H; j++) s += p[idxW2(c, j)] * h[j];
        pr[c] = s;
        maior = max(maior, s);
    }

    // softmax (subtrai o maior logit para não estourar o exp)
    double soma = 0;
    for (int c = 0; c < RNA_C; c++) {
        pr[c] = exp(pr[c] - maior);
        soma += pr[c];
    }
    for (int c = 0; c < RNA_C; c++) pr[c] /= soma;
}

// == treino

template <typename Gerador>
static Rede inicializarRede(Gerador& rng) {
    normal_distribution<double> gauss(0.0, 1.0);
    Rede rede;
    rede.p.assign(RNA_P, 0.0);
    for (int i = 0; i < RNA_B1; i++) rede.p[i] = gauss(rng) / sqrt((double)RNA_N);
    for (int i = RNA_W2; i < RNA_B2; i++) rede.p[i] = gauss(rng) / sqrt((double)RNA_H);
    return rede;
}

// retropropagação de uma amostra; soma o gradiente da entropia cruzada ponderada em g
static void acumularGradiente(const Rede& rede, const double* x, const double* h, const double* pr,
                              int classe, double peso, double somaPeso, vector<double>& g) {
    // gradiente em relação aos logits
    double dl[RNA_C];
    for (int c = 0; c < RNA_C; c++) {
        double alvo = 0.0;
        if (c == classe) alvo = 1.0;
        dl[c] = (pr[c] - alvo) * peso / somaPeso;
    }

    // camada de saída
    for (int c = 0; c < RNA_C; c++) {
        g[idxB2(c)] += dl[c];
        for (int j = 0; j < RNA_H; j++) g[idxW2(c, j)] += dl[c] * h[j];
    }

    // camada oculta (derivada da tanh: 1 - h^2)
    for (int j = 0; j < RNA_H; j++) {
        double dh = 0;
        for (int c = 0; c < RNA_C; c++) dh += dl[c] * rede.p[idxW2(c, j)];
        double dz = dh * (1.0 - h[j] * h[j]);
        g[idxB1(j)] += dz;
        for (int k = 0; k < RNA_N; k++) g[idxW1(j, k)] += dz * x[k];
    }
}

// L2 nos pesos (não nos vieses)
static void somarDecaimentoL2(const Rede& rede, vector<double>& g) {
    for (int i = 0; i < RNA_B1; i++) g[i] += RNA_DECAIMENTO * rede.p[i];
    for (int i = RNA_W2; i < RNA_B2; i++) g[i] += RNA_DECAIMENTO * rede.p[i];
}

struct EstadoAdam {
    vector<double> m, v;
    EstadoAdam() : m(RNA_P, 0.0), v(RNA_P, 0.0) {}
};

static void passoAdam(Rede& rede, const vector<double>& g, EstadoAdam& adam, int epoca) {
    double taxa = RNA_TAXA * (1.0 - RNA_QUEDA_TAXA * (double)epoca / RNA_EPOCAS);
    double c1 = 1.0 - pow(ADAM_BETA1, epoca);
    double c2 = 1.0 - pow(ADAM_BETA2, epoca);
    for (int i = 0; i < RNA_P; i++) {
        adam.m[i] = ADAM_BETA1 * adam.m[i] + (1 - ADAM_BETA1) * g[i];
        adam.v[i] = ADAM_BETA2 * adam.v[i] + (1 - ADAM_BETA2) * g[i] * g[i];
        rede.p[i] -= taxa * (adam.m[i] / c1) / (sqrt(adam.v[i] / c2) + ADAM_EPSILON);
    }
}

static Rede treinarRede(const vector<vector<double>>& X, const vector<int>& y, const vector<double>& peso, unsigned semente) {
    int n = (int)X.size();
    mt19937 rng(semente);
    normal_distribution<double> gauss(0.0, 1.0);

    Rede rede = inicializarRede(rng);

    double somaPeso = 0;
    for (int i = 0; i < n; i++) somaPeso += peso[i];

    vector<double> g(RNA_P);
    EstadoAdam adam;
    double x[RNA_N];
    double h[RNA_H];
    double pr[RNA_C];

    for (int epoca = 1; epoca <= RNA_EPOCAS; epoca++) {
        fill(g.begin(), g.end(), 0.0);

        for (int i = 0; i < n; i++) {
            for (int k = 0; k < RNA_N; k++) x[k] = X[i][k] + RNA_RUIDO * gauss(rng);
            propagar(rede, x, h, pr);
            acumularGradiente(rede, x, h, pr, y[i], peso[i], somaPeso, g);
        }

        somarDecaimentoL2(rede, g);
        passoAdam(rede, g, adam, epoca);
    }
    return rede;
}

// pesos das amostras: 1 / (tamanho do grupo) / (grupos da espécie).
// grupo < 0 (desconhecido) conta como um grupo de uma amostra só.
static vector<double> pesosPorGrupo(const vector<Amostra>& amostras) {
    int n = (int)amostras.size();

    vector<long> chave(n);
    map<long, int> tamanho;
    for (int i = 0; i < n; i++) {
        if (amostras[i].grupo >= 0) chave[i] = amostras[i].grupo;
        else chave[i] = CHAVE_GRUPO_DESCONHECIDO + i;
        tamanho[chave[i]]++;
    }

    vector<set<long>> gruposDaEspecie(N_ESPECIES);
    for (int i = 0; i < n; i++) gruposDaEspecie[amostras[i].especie].insert(chave[i]);

    vector<double> peso(n);
    for (int i = 0; i < n; i++) {
        peso[i] = 1.0 / tamanho[chave[i]] / (double)gruposDaEspecie[amostras[i].especie].size();
    }
    return peso;
}

// == padronização

// média e desvio de cada descritor
static void calcularPadronizacao(const vector<Amostra>& amostras, ModeloRNA& modelo) {
    int n = (int)amostras.size();
    modelo.media.assign(N_DESC, 0.0);
    modelo.desvio.assign(N_DESC, 0.0);
    for (int k = 0; k < N_DESC; k++) {
        for (int i = 0; i < n; i++) modelo.media[k] += amostras[i].d[k];
        modelo.media[k] /= n;

        for (int i = 0; i < n; i++) {
            double dif = amostras[i].d[k] - modelo.media[k];
            modelo.desvio[k] += dif * dif;
        }
        modelo.desvio[k] = sqrt(modelo.desvio[k] / n) + 1e-9;
    }
}

// descritor[N] -> saida[N] padronizada
static void padronizar(const ModeloRNA& modelo, const double* descritor, double* saida) {
    for (int k = 0; k < RNA_N; k++) saida[k] = (descritor[k] - modelo.media[k]) / modelo.desvio[k];
}

// == interface

ModeloRNA treinarRNA(const vector<Amostra>& amostras, unsigned semente = 1) {
    ModeloRNA modelo;
    int n = (int)amostras.size();
    if (n < 2) return modelo;

    calcularPadronizacao(amostras, modelo);

    vector<vector<double>> X(n, vector<double>(N_DESC));
    vector<int> y(n);
    for (int i = 0; i < n; i++) {
        padronizar(modelo, &amostras[i].d[0], X[i].data());
        y[i] = amostras[i].especie;
    }
    vector<double> peso = pesosPorGrupo(amostras);

    for (int r = 0; r < RNA_REDES; r++) modelo.redes.push_back(treinarRede(X, y, peso, semente * 1000 + r));
    modelo.valido = true;
    return modelo;
}

// média das probabilidades das redes do comitê
vector<double> probabilidadesRNA(const ModeloRNA& modelo, const vector<double>& descritor) {
    vector<double> media(RNA_C, 0.0);
    double x[RNA_N];
    double h[RNA_H];
    double pr[RNA_C];

    padronizar(modelo, &descritor[0], x);
    for (const Rede& r : modelo.redes) {
        propagar(r, x, h, pr);
        for (int c = 0; c < RNA_C; c++) media[c] += pr[c] / modelo.redes.size();
    }
    return media;
}

// espécie prevista; confianca = probabilidade da espécie vencedora
int classificarRNA(const ModeloRNA& modelo, const vector<double>& descritor, double* confianca = nullptr) {
    if (!modelo.valido) return -1;
    vector<double> prob = probabilidadesRNA(modelo, descritor);
    int melhor = (int)(max_element(prob.begin(), prob.end()) - prob.begin());
    if (confianca) *confianca = prob[melhor];
    return melhor;
}

// == arquivo

static void escreverValores(ostream& f, const vector<double>& valores) {
    for (double v : valores) f << " " << v;
}

static void lerValores(istream& f, double* destino, int n) {
    for (int i = 0; i < n; i++) f >> destino[i];
}

bool salvarRNA(const ModeloRNA& modelo, const string& caminho) {
    ofstream f(caminho);
    if (!f) return false;

    f << setprecision(12);
    f << "MODELO_RNA 1\nN " << RNA_N << " H " << RNA_H << " C " << RNA_C << " redes " << modelo.redes.size() << "\nmedia";
    escreverValores(f, modelo.media);
    f << "\ndesvio";
    escreverValores(f, modelo.desvio);
    f << "\n";
    for (const Rede& r : modelo.redes) {
        f << "rede";
        escreverValores(f, r.p);
        f << "\n";
    }
    return true;
}

ModeloRNA carregarRNA(const string& caminho) {
    ModeloRNA modelo;
    ifstream f(caminho);
    if (!f) return modelo;

    // cabeçalho: MODELO_RNA <versão> N <n> H <h> C <c> redes <nr>
    string cab, ver, rN, rH, rC, rR;
    int n = 0, h = 0, c = 0, nr = 0;
    f >> cab >> ver >> rN >> n >> rH >> h >> rC >> c >> rR >> nr;
    if (cab != "MODELO_RNA" || n != RNA_N || h != RNA_H || c != RNA_C || nr <= 0) return modelo;

    modelo.media.assign(N_DESC, 0.0);
    modelo.desvio.assign(N_DESC, 1.0);
    string rotulo;
    while (f >> rotulo) {
        if (rotulo == "media") {
            lerValores(f, modelo.media.data(), N_DESC);
        } else if (rotulo == "desvio") {
            lerValores(f, modelo.desvio.data(), N_DESC);
        } else if (rotulo == "rede") {
            Rede r;
            r.p.assign(RNA_P, 0.0);
            lerValores(f, r.p.data(), RNA_P);
            modelo.redes.push_back(r);
        }
    }
    modelo.valido = ((int)modelo.redes.size() == nr);
    return modelo;
}
