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

// dimensões da rede (N = entradas/descritores, H = neurônios ocultos, C = classes/espécies)
const int RNA_N = N_DESC;
const int RNA_H = RNA_OCULTOS;
const int RNA_C = N_ESPECIES;

// parâmetros de uma rede, num vetor só, na ordem W1[H*N] | b1[H] | W2[C*H] | b2[C]
// (W = pesos, b = vieses; RNA_B1, RNA_W2 e RNA_B2 são onde cada parte começa)
const int RNA_B1 = RNA_H * RNA_N;
const int RNA_W2 = RNA_B1 + RNA_H;
const int RNA_B2 = RNA_W2 + RNA_C * RNA_H;
const int RNA_P = RNA_B2 + RNA_C;

// posição de cada parâmetro no vetor
static inline int idxW1(int oculto, int entrada) { return oculto * RNA_N + entrada; }  // peso entrada -> oculto
static inline int idxB1(int oculto) { return RNA_B1 + oculto; }                        // viés do oculto
static inline int idxW2(int saida, int oculto) { return RNA_W2 + saida * RNA_H + oculto; }  // peso oculto -> saída
static inline int idxB2(int saida) { return RNA_B2 + saida; }                          // viés da saída

// uma rede = seu vetor de parâmetros
struct Rede {
    vector<double> parametros;
};

// modelo completo (padronização dos descritores + redes do comitê)
struct ModeloRNA {
    bool valido = false;
    vector<double> media, desvio;
    vector<Rede> redes;
};

// propagação, entrada[N] -> oculta[H] (camada oculta) -> probabilidades[C]
static void propagar(const Rede& rede, const double* entrada, double* oculta, double* probabilidades) {
    const double* parametros = rede.parametros.data();

    // camada oculta, soma ponderada das entradas + viés, passando pela tanh
    for (int j = 0; j < RNA_H; j++) {
        double soma = parametros[idxB1(j)];
        for (int k = 0; k < RNA_N; k++) {
            soma += parametros[idxW1(j, k)] * entrada[k];
        }
        oculta[j] = tanh(soma);
    }

    // camada de saída, um valor (logit) por espécie
    double maior = -1e300;
    for (int c = 0; c < RNA_C; c++) {
        double soma = parametros[idxB2(c)];
        for (int j = 0; j < RNA_H; j++) {
            soma += parametros[idxW2(c, j)] * oculta[j];
        }
        probabilidades[c] = soma;
        maior = max(maior, soma);
    }

    // softmax (subtrai o maior logit para não estourar o exp)
    double soma = 0;
    for (int c = 0; c < RNA_C; c++) {
        probabilidades[c] = exp(probabilidades[c] - maior);
        soma += probabilidades[c];
    }
    for (int c = 0; c < RNA_C; c++) {
        probabilidades[c] /= soma;
    }
}

// == treino

// pesos iniciais aleatórios (gaussiana dividida pela raiz do nº de entradas da camada); vieses em 0
template <typename Gerador>
static Rede inicializarRede(Gerador& gerador) {
    normal_distribution<double> gauss(0.0, 1.0);
    Rede rede;
    rede.parametros.assign(RNA_P, 0.0);
    for (int i = 0; i < RNA_B1; i++) {
        rede.parametros[i] = gauss(gerador) / sqrt((double)RNA_N);
    }
    for (int i = RNA_W2; i < RNA_B2; i++) {
        rede.parametros[i] = gauss(gerador) / sqrt((double)RNA_H);
    }
    return rede;
}

// retropropagação de uma amostra; soma o gradiente da entropia cruzada ponderada em gradiente
static void acumularGradiente(const Rede& rede, const double* entrada, const double* oculta, const double* probabilidades,
                              int classe, double peso, double soma_pesos, vector<double>& gradiente) {
    // gradiente em relação aos logits = (probabilidade - alvo), ponderado pelo peso da amostra
    double delta_saida[RNA_C];
    for (int c = 0; c < RNA_C; c++) {
        double alvo = 0.0;
        if (c == classe) {
            alvo = 1.0;
        }
        delta_saida[c] = (probabilidades[c] - alvo) * peso / soma_pesos;
    }

    // camada de saída
    for (int c = 0; c < RNA_C; c++) {
        gradiente[idxB2(c)] += delta_saida[c];
        for (int j = 0; j < RNA_H; j++) {
            gradiente[idxW2(c, j)] += delta_saida[c] * oculta[j];
        }
    }

    // camada oculta, erro que volta de cada neurônio oculto (derivada da tanh = 1 - h^2)
    for (int j = 0; j < RNA_H; j++) {
        double erro_oculto = 0;
        for (int c = 0; c < RNA_C; c++) {
            erro_oculto += delta_saida[c] * rede.parametros[idxW2(c, j)];
        }
        double delta_oculto = erro_oculto * (1.0 - oculta[j] * oculta[j]);
        gradiente[idxB1(j)] += delta_oculto;
        for (int k = 0; k < RNA_N; k++) {
            gradiente[idxW1(j, k)] += delta_oculto * entrada[k];
        }
    }
}

// L2 nos pesos (não nos vieses), puxa os pesos para perto de zero e evita sobreajuste
static void somarDecaimentoL2(const Rede& rede, vector<double>& gradiente) {
    for (int i = 0; i < RNA_B1; i++) {
        gradiente[i] += RNA_DECAIMENTO * rede.parametros[i];
    }
    for (int i = RNA_W2; i < RNA_B2; i++) {
        gradiente[i] += RNA_DECAIMENTO * rede.parametros[i];
    }
}

// memória do Adam (média móvel do gradiente e média móvel do gradiente ao quadrado)
struct EstadoAdam {
    vector<double> media_gradiente, media_quadrado;
    EstadoAdam() : media_gradiente(RNA_P, 0.0), media_quadrado(RNA_P, 0.0) {}
};

// um passo do Adam; a taxa de aprendizado diminui linearmente ao longo das épocas
static void passoAdam(Rede& rede, const vector<double>& gradiente, EstadoAdam& adam, int epoca) {
    double taxa = RNA_TAXA * (1.0 - RNA_QUEDA_TAXA * (double)epoca / RNA_EPOCAS);
    // correção do viés das médias móveis (elas começam em zero)
    double correcao_media = 1.0 - pow(ADAM_BETA1, epoca);
    double correcao_quadrado = 1.0 - pow(ADAM_BETA2, epoca);
    for (int i = 0; i < RNA_P; i++) {
        adam.media_gradiente[i] = ADAM_BETA1 * adam.media_gradiente[i] + (1 - ADAM_BETA1) * gradiente[i];
        adam.media_quadrado[i] = ADAM_BETA2 * adam.media_quadrado[i] + (1 - ADAM_BETA2) * gradiente[i] * gradiente[i];
        rede.parametros[i] -= taxa * (adam.media_gradiente[i] / correcao_media) / (sqrt(adam.media_quadrado[i] / correcao_quadrado) + ADAM_EPSILON);
    }
}

// treina uma rede com as amostras já padronizadas (entradas), suas classes e pesos
// a cada época soma o gradiente de todas as amostras e dá um único passo
static Rede treinarRede(const vector<vector<double>>& entradas, const vector<int>& classes, const vector<double>& peso, unsigned semente) {
    int total_amostras = (int)entradas.size();
    mt19937 gerador(semente);
    normal_distribution<double> gauss(0.0, 1.0);

    Rede rede = inicializarRede(gerador);

    double soma_pesos = 0;
    for (int i = 0; i < total_amostras; i++) {
        soma_pesos += peso[i];
    }

    vector<double> gradiente(RNA_P);
    EstadoAdam adam;
    double entrada[RNA_N];
    double oculta[RNA_H];
    double probabilidades[RNA_C];

    for (int epoca = 1; epoca <= RNA_EPOCAS; epoca++) {
        fill(gradiente.begin(), gradiente.end(), 0.0);

        for (int i = 0; i < total_amostras; i++) {
            // ruído gaussiano nas entradas, a rede vê versões levemente diferentes de cada folha
            for (int k = 0; k < RNA_N; k++) {
                entrada[k] = entradas[i][k] + RNA_RUIDO * gauss(gerador);
            }
            propagar(rede, entrada, oculta, probabilidades);
            acumularGradiente(rede, entrada, oculta, probabilidades, classes[i], peso[i], soma_pesos, gradiente);
        }

        somarDecaimentoL2(rede, gradiente);
        passoAdam(rede, gradiente, adam, epoca);
    }
    return rede;
}

// pesos das amostras = 1 / (tamanho do grupo) / (grupos da espécie).
// grupo < 0 (desconhecido) conta como um grupo de uma amostra só.
// Assim cada folha física pesa o mesmo (não importa em quantas fotos aparece)
// e cada espécie pesa o mesmo no total.
static vector<double> pesosPorGrupo(const vector<Amostra>& amostras) {
    int total_amostras = (int)amostras.size();

    vector<long> chave(total_amostras);
    map<long, int> tamanho;
    for (int i = 0; i < total_amostras; i++) {
        if (amostras[i].grupo >= 0) {
            chave[i] = amostras[i].grupo;
        } else {
            chave[i] = CHAVE_GRUPO_DESCONHECIDO + i;
        }
        tamanho[chave[i]]++;
    }

    vector<set<long>> grupos_da_especie(N_ESPECIES);
    for (int i = 0; i < total_amostras; i++) {
        grupos_da_especie[amostras[i].especie].insert(chave[i]);
    }

    vector<double> peso(total_amostras);
    for (int i = 0; i < total_amostras; i++) {
        peso[i] = 1.0 / tamanho[chave[i]] / (double)grupos_da_especie[amostras[i].especie].size();
    }
    return peso;
}

// == padronização

// média e desvio de cada descritor (para deixar todos na mesma escala)
static void calcularPadronizacao(const vector<Amostra>& amostras, ModeloRNA& modelo) {
    int total_amostras = (int)amostras.size();
    modelo.media.assign(N_DESC, 0.0);
    modelo.desvio.assign(N_DESC, 0.0);
    for (int k = 0; k < N_DESC; k++) {
        for (int i = 0; i < total_amostras; i++) {
            modelo.media[k] += amostras[i].descritor[k];
        }
        modelo.media[k] /= total_amostras;

        for (int i = 0; i < total_amostras; i++) {
            double diferenca = amostras[i].descritor[k] - modelo.media[k];
            modelo.desvio[k] += diferenca * diferenca;
        }
        modelo.desvio[k] = sqrt(modelo.desvio[k] / total_amostras) + 1e-9;  // + 1e-9 evita divisão por zero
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
    int total_amostras = (int)amostras.size();
    if (total_amostras < 2) {
        return modelo;
    }

    calcularPadronizacao(amostras, modelo);

    vector<vector<double>> entradas(total_amostras, vector<double>(N_DESC));
    vector<int> classes(total_amostras);
    for (int i = 0; i < total_amostras; i++) {
        padronizar(modelo, &amostras[i].descritor[0], entradas[i].data());
        classes[i] = amostras[i].especie;
    }
    vector<double> peso = pesosPorGrupo(amostras);

    // cada rede do comitê começa de uma semente diferente
    for (int r = 0; r < RNA_REDES; r++) {
        modelo.redes.push_back(treinarRede(entradas, classes, peso, semente * 1000 + r));
    }
    modelo.valido = true;
    return modelo;
}

// média das probabilidades das redes do comitê
vector<double> probabilidadesRNA(const ModeloRNA& modelo, const vector<double>& descritor) {
    vector<double> media(RNA_C, 0.0);
    double entrada[RNA_N];
    double oculta[RNA_H];
    double probabilidades[RNA_C];

    padronizar(modelo, &descritor[0], entrada);
    for (const Rede& rede : modelo.redes) {
        propagar(rede, entrada, oculta, probabilidades);
        for (int c = 0; c < RNA_C; c++) {
            media[c] += probabilidades[c] / modelo.redes.size();
        }
    }
    return media;
}

// espécie prevista; confianca = probabilidade da espécie vencedora
int classificarRNA(const ModeloRNA& modelo, const vector<double>& descritor, double* confianca = nullptr) {
    if (!modelo.valido) {
        return -1;
    }
    vector<double> probabilidades = probabilidadesRNA(modelo, descritor);
    int melhor = (int)(max_element(probabilidades.begin(), probabilidades.end()) - probabilidades.begin());
    if (confianca) {
        *confianca = probabilidades[melhor];
    }
    return melhor;
}

// == arquivo

// escreve os valores separados por espaço
static void escreverValores(ostream& arquivo, const vector<double>& valores) {
    for (double valor : valores) {
        arquivo << " " << valor;
    }
}

// lê "quantidade" valores para o vetor destino
static void lerValores(istream& arquivo, double* destino, int quantidade) {
    for (int i = 0; i < quantidade; i++) {
        arquivo >> destino[i];
    }
}

// grava o modelo em texto (cabeçalho, média, desvio e uma linha "rede" por rede do comitê)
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
    for (const Rede& rede : modelo.redes) {
        arquivo << "rede";
        escreverValores(arquivo, rede.parametros);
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

    // cabeçalho no formato MODELO_RNA <versão> N <n> H <h> C <c> redes <quantidade>
    string cabecalho, versao, rotulo_n, rotulo_h, rotulo_c, rotulo_redes;
    int quantidade_entradas = 0, quantidade_ocultos = 0, quantidade_classes = 0, quantidade_redes = 0;
    arquivo >> cabecalho >> versao >> rotulo_n >> quantidade_entradas >> rotulo_h >> quantidade_ocultos >> rotulo_c >> quantidade_classes >> rotulo_redes >> quantidade_redes;
    if (cabecalho != "MODELO_RNA" || quantidade_entradas != RNA_N || quantidade_ocultos != RNA_H || quantidade_classes != RNA_C || quantidade_redes <= 0) {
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
            Rede rede;
            rede.parametros.assign(RNA_P, 0.0);
            lerValores(arquivo, rede.parametros.data(), RNA_P);
            modelo.redes.push_back(rede);
        }
    }
    modelo.valido = ((int)modelo.redes.size() == quantidade_redes);
    return modelo;
}
