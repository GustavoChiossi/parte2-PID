#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace std;

const int AG_LADO_MINIATURA = 200;    // lado da miniatura de cada folha, em pixels
const int AG_FAIXA_TEXTO = 34;        // faixa com o texto abaixo da miniatura
const int AG_MARGEM = 6;
const int AG_POR_LINHA = 7;           // miniaturas por linha na folha de contato

// pesos de cada parte do vetor de forma na distancia entre duas folhas
const double AG_PESO_ESCALARES = 1.0; // aspecto, extensao, solidez, circularidade, rugosidade, assimetria
const double AG_PESO_PERFIL = 0.5;    // cada uma das 10 faixas do perfil de largura
const double AG_PESO_AREA = 2.0;      // log da area relativa (ponha 0 se a distancia da camera variar entre fotos)

struct FolhaAg {
    string arquivo;          // ex.: IMG_20230504_090659.bmp
    string etiqueta;         // texto da miniatura: ultimos 6 caracteres do nome + " L" + numero da folha
    int foto = 0;            // posicao da foto na ordem alfabetica
    int indice = 0;          // numero da folha na foto (1..n), o mesmo desenhado em saida/*_fronteira.bmp
    vector<double> forma;    // vetor de forma (padronizado em padronizarForma)
    ImagemRGB miniatura;
};

struct Fusao {
    int a, b;                // clusters fundidos (indices de folhas representantes)
    double dist;
};

static string cortarEspacos(const string& texto) {
    size_t ini = 0, fim = texto.size();
    while (ini < fim && isspace((unsigned char)texto[ini])) ini++;
    while (fim > ini && isspace((unsigned char)texto[fim - 1])) fim--;
    return texto.substr(ini, fim - ini);
}

static bool soDigitos(const string& texto) {
    if (texto.empty()) return false;
    for (size_t i = 0; i < texto.size(); i++) {
        if (!isdigit((unsigned char)texto[i])) return false;
    }
    return true;
}

static vector<string> listarBmps(const string& diretorio) {
    vector<string> nomes;
    for (auto& entrada : filesystem::directory_iterator(diretorio)) {
        string extensao = entrada.path().extension().string();
        for (size_t i = 0; i < extensao.size(); i++) extensao[i] = (char)tolower((unsigned char)extensao[i]);
        if (extensao == ".bmp") nomes.push_back(entrada.path().filename().string());
    }
    sort(nomes.begin(), nomes.end());
    return nomes;
}

static string numeroComDoisDigitos(int n) {
    string t = to_string(n);
    return t.size() < 2 ? "0" + t : t;
}

// Recorta a folha, tira o fundo (branco) e gira para que o eixo principal fique
// na horizontal, com o lado mais fino sempre do mesmo lado (mesma convencao de
// descritores.cpp). Assim a mesma folha aparece com a mesma orientacao nas fotos.
static ImagemRGB miniaturaAlinhada(ImagemRGB& imagem, Folha& folha, int lado) {
    ImagemRGB saida;
    saida.largura = lado;
    saida.altura = lado;
    saida.dados.assign((size_t)lado * lado * 3, 255);

    vector<Ponto>& px = folha.pixels;
    int n = (int)px.size();
    if (n < 10) return saida;

    double cx = 0, cy = 0;
    int xmin = px[0].x, xmax = px[0].x, ymin = px[0].y, ymax = px[0].y;
    for (int i = 0; i < n; i++) {
        cx += px[i].x;
        cy += px[i].y;
        xmin = min(xmin, px[i].x); xmax = max(xmax, px[i].x);
        ymin = min(ymin, px[i].y); ymax = max(ymax, px[i].y);
    }
    cx /= n;
    cy /= n;

    double m20 = 0, m02 = 0, m11 = 0;
    for (int i = 0; i < n; i++) {
        double dx = px[i].x - cx, dy = px[i].y - cy;
        m20 += dx * dx; m02 += dy * dy; m11 += dx * dy;
    }
    double angulo = 0.5 * atan2(2 * m11, m20 - m02);
    double c = cos(angulo), s = sin(angulo);

    // projecao nos eixos principais (u = eixo maior, v = eixo menor)
    vector<double> u(n), v(n);
    double umedio = 0;
    for (int i = 0; i < n; i++) {
        double dx = px[i].x - cx, dy = px[i].y - cy;
        u[i] = dx * c + dy * s;
        v[i] = -dx * s + dy * c;
        umedio += u[i];
    }
    umedio /= n;

    double terceiro = 0;
    for (int i = 0; i < n; i++) terceiro += (u[i] - umedio) * (u[i] - umedio) * (u[i] - umedio);
    double sinal = terceiro < 0 ? -1.0 : 1.0;

    double umin = 1e18, umax = -1e18, vmin = 1e18, vmax = -1e18;
    for (int i = 0; i < n; i++) {
        double ui = u[i] * sinal;
        umin = min(umin, ui); umax = max(umax, ui);
        vmin = min(vmin, v[i]); vmax = max(vmax, v[i]);
    }
    double L = umax - umin + 1, W = vmax - vmin + 1;
    double escala = (lado - 8.0) / max(L, W);
    double umid = (umin + umax) / 2, vmid = (vmin + vmax) / 2;

    // mascara da folha dentro da caixa envolvente
    int larg = xmax - xmin + 1, alt = ymax - ymin + 1;
    vector<uint8_t> mascara((size_t)larg * alt, 0);
    for (int i = 0; i < n; i++) mascara[(size_t)(px[i].y - ymin) * larg + (px[i].x - xmin)] = 1;

    // mapeamento inverso com 3x3 amostras por pixel de saida (suaviza a reducao)
    const int SS = 3;
    for (int qy = 0; qy < lado; qy++) {
        for (int qx = 0; qx < lado; qx++) {
            int soma[3] = {0, 0, 0};
            for (int sy = 0; sy < SS; sy++) {
                for (int sx = 0; sx < SS; sx++) {
                    double fx = qx + (sx + 0.5) / SS, fy = qy + (sy + 0.5) / SS;
                    double uu = (fx - lado / 2.0) / escala + umid;
                    double vv = (fy - lado / 2.0) / escala + vmid;
                    double ur = uu * sinal;
                    double dx = ur * c - vv * s, dy = ur * s + vv * c;
                    int xi = (int)lround(cx + dx), yi = (int)lround(cy + dy);
                    bool dentro = xi >= xmin && xi <= xmax && yi >= ymin && yi <= ymax
                                  && mascara[(size_t)(yi - ymin) * larg + (xi - xmin)];
                    if (dentro) {
                        uint8_t* p = imagem.pixel(xi, yi);
                        soma[0] += p[0]; soma[1] += p[1]; soma[2] += p[2];
                    } else {
                        soma[0] += 255; soma[1] += 255; soma[2] += 255;
                    }
                }
            }
            uint8_t* q = saida.pixel(qx, qy);
            for (int k = 0; k < 3; k++) q[k] = (uint8_t)(soma[k] / (SS * SS));
        }
    }
    return saida;
}

// segmenta cada foto, descreve cada folha e guarda a miniatura (a foto em si e
// descartada em seguida, para nao ocupar memoria com 35 imagens)
static void coletarFolhas(const string& diretorio, int limiarSeg,
                          vector<string>& fotos, vector<FolhaAg>& folhas) {
    fotos = listarBmps(diretorio);

    for (int f = 0; f < (int)fotos.size(); f++) {
        ImagemRGB imagem;
        if (!abrirImagem(diretorio + "/" + fotos[f], imagem)) {
            cout << "Erro abertura imagem " << diretorio << "/" << fotos[f] << endl;
            continue;
        }

        ResultadoAnalise analise = analisarImagem(imagem, limiarSeg, true);
        CorFundo fundo = estimarFundo(imagem, analise.folhas);

        string stem = filesystem::path(fotos[f]).stem().string();
        string fim = stem.size() > 6 ? stem.substr(stem.size() - 6) : stem;
        for (size_t i = 0; i < fim.size(); i++) fim[i] = (char)toupper((unsigned char)fim[i]);

        for (int i = 0; i < (int)analise.folhas.size(); i++) {
            Folha& fo = analise.folhas[i];
            vector<double> d = calcularDescritores(imagem, fo, fundo);

            FolhaAg g;
            g.arquivo = fotos[f];
            g.foto = f;
            g.indice = i + 1;
            g.etiqueta = fim + " L" + to_string(i + 1);

            // so forma: d[0..15] = 6 escalares + perfil de largura (10 faixas); mais o log da area relativa
            g.forma.assign(d.begin(), d.begin() + 6 + NB_PERFIL);
            double areaRelativa = (double)fo.pixels.size() / ((double)imagem.largura * imagem.altura);
            g.forma.push_back(log(max(areaRelativa, 1e-9)));

            g.miniatura = miniaturaAlinhada(imagem, fo, AG_LADO_MINIATURA);
            folhas.push_back(move(g));
        }

        cout << "  [" << (f + 1) << "/" << fotos.size() << "] " << fotos[f] << ": "
             << analise.folhas.size() << " folha(s)" << endl;
    }
}

// z-score global de cada componente e vetor de pesos
static vector<double> padronizarForma(vector<FolhaAg>& folhas) {
    int n = (int)folhas.size();
    int nf = (int)folhas[0].forma.size();
    vector<double> pesos(nf);

    for (int k = 0; k < nf; k++) {
        double media = 0;
        for (int i = 0; i < n; i++) media += folhas[i].forma[k];
        media /= n;
        double var = 0;
        for (int i = 0; i < n; i++) var += (folhas[i].forma[k] - media) * (folhas[i].forma[k] - media);
        double desvio = sqrt(var / n) + 1e-9;
        for (int i = 0; i < n; i++) folhas[i].forma[k] = (folhas[i].forma[k] - media) / desvio;

        if (k < 6) pesos[k] = AG_PESO_ESCALARES;
        else if (k < 6 + NB_PERFIL) pesos[k] = AG_PESO_PERFIL;
        else pesos[k] = AG_PESO_AREA;
    }
    return pesos;
}

static double distanciaForma(const FolhaAg& a, const FolhaAg& b, const vector<double>& pesos) {
    double soma = 0, total = 0;
    for (int k = 0; k < (int)pesos.size(); k++) {
        double dif = a.forma[k] - b.forma[k];
        soma += pesos[k] * dif * dif;
        total += pesos[k];
    }
    return total > 0 ? sqrt(soma / total) : 0;
}

// ligacao media (UPGMA) com restricao: clusters que contem folhas de uma mesma
// foto nunca sao fundidos. Devolve todas as fusoes possiveis, em ordem crescente
// de distancia (a distancia nao decresce, pois a ligacao media e monotona).
static vector<Fusao> agruparHierarquico(const vector<vector<double>>& d0, const vector<int>& fotoDe) {
    int n = (int)d0.size();
    vector<vector<double>> D = d0;
    vector<vector<char>> bloqueado(n, vector<char>(n, 0));
    for (int i = 0; i < n; i++) {
        for (int j = i + 1; j < n; j++) {
            if (fotoDe[i] == fotoDe[j]) bloqueado[i][j] = bloqueado[j][i] = 1;
        }
    }

    vector<int> tamanho(n, 1);
    vector<char> ativo(n, 1);
    vector<Fusao> fusoes;

    while (true) {
        int bi = -1, bj = -1;
        double melhor = 1e300;
        for (int i = 0; i < n; i++) {
            if (!ativo[i]) continue;
            for (int j = i + 1; j < n; j++) {
                if (!ativo[j] || bloqueado[i][j]) continue;
                if (D[i][j] < melhor) {
                    melhor = D[i][j];
                    bi = i;
                    bj = j;
                }
            }
        }
        if (bi < 0) break;   // so restam pares bloqueados

        fusoes.push_back({bi, bj, melhor});

        for (int k = 0; k < n; k++) {
            if (!ativo[k] || k == bi || k == bj) continue;
            double novo = (tamanho[bi] * D[bi][k] + tamanho[bj] * D[bj][k]) / (tamanho[bi] + tamanho[bj]);
            D[bi][k] = D[k][bi] = novo;
            char bloq = (bloqueado[bi][k] || bloqueado[bj][k]) ? 1 : 0;
            bloqueado[bi][k] = bloqueado[k][bi] = bloq;
        }
        tamanho[bi] += tamanho[bj];
        ativo[bj] = 0;
    }
    return fusoes;
}

// corte automatico: maior salto relativo entre fusoes consecutivas, so entre os
// cortes que deixam no maximo metade das folhas como grupos. A ideia: fusoes
// "mesma folha em outra foto" tem distancia pequena; "folhas diferentes", grande.
static double escolherLimiarAutomatico(const vector<Fusao>& fusoes, int n) {
    int M = (int)fusoes.size();
    if (M == 0) return 0;
    if (M == 1) return fusoes[0].dist;

    int escolhido = -1;
    double melhorRazao = 0;
    for (int m = 0; m + 1 < M; m++) {
        int restantes = n - m - 1;
        if (restantes > n / 2) continue;
        double razao = fusoes[m + 1].dist / (fusoes[m].dist + 0.05);
        if (razao > melhorRazao) {
            melhorRazao = razao;
            escolhido = m;
        }
    }
    if (escolhido < 0) escolhido = M / 2;
    return (fusoes[escolhido].dist + fusoes[escolhido + 1].dist) / 2;
}

static int acharRaiz(vector<int>& pai, int x) {
    while (pai[x] != x) {
        pai[x] = pai[pai[x]];
        x = pai[x];
    }
    return x;
}

static bool salvarFolhaDeContato(vector<FolhaAg>& folhas, const vector<int>& membros, const string& caminho) {
    int n = (int)membros.size();
    int colunas = min(n, AG_POR_LINHA);
    int linhas = (n + AG_POR_LINHA - 1) / AG_POR_LINHA;
    int celulaL = AG_LADO_MINIATURA + AG_MARGEM;
    int celulaA = AG_LADO_MINIATURA + AG_FAIXA_TEXTO + AG_MARGEM;

    ImagemRGB contato;
    contato.largura = colunas * celulaL + AG_MARGEM;
    contato.altura = linhas * celulaA + AG_MARGEM;
    contato.dados.assign((size_t)contato.largura * contato.altura * 3, 90);

    static const uint8_t amarelo[3] = {255, 235, 0};

    for (int i = 0; i < n; i++) {
        FolhaAg& f = folhas[membros[i]];
        int x0 = AG_MARGEM + (i % AG_POR_LINHA) * celulaL;
        int y0 = AG_MARGEM + (i / AG_POR_LINHA) * celulaA;

        for (int y = 0; y < AG_LADO_MINIATURA; y++) {
            for (int x = 0; x < AG_LADO_MINIATURA; x++) {
                uint8_t* destino = contato.pixel(x0 + x, y0 + y);
                uint8_t* origem = f.miniatura.pixel(x, y);
                destino[0] = origem[0]; destino[1] = origem[1]; destino[2] = origem[2];
            }
        }
        for (int y = 0; y < AG_FAIXA_TEXTO; y++) {
            for (int x = 0; x < AG_LADO_MINIATURA; x++) {
                uint8_t* destino = contato.pixel(x0 + x, y0 + AG_LADO_MINIATURA + y);
                destino[0] = destino[1] = destino[2] = 50;
            }
        }
        escreverTexto(contato, f.etiqueta, x0 + AG_LADO_MINIATURA / 2, y0 + AG_LADO_MINIATURA + AG_FAIXA_TEXTO / 2, 3, amarelo);
    }
    return salvarImagem(caminho, contato);
}

// segmenta, agrupa, imprime o diagnostico e grava:
//   saida/grupos.csv           arquivo;indice;grupo
//   saida/especies_grupos.csv  grupo;especie;...   (voce preenche a coluna especie)
//   saida/grupo_NN.bmp         folha de contato de cada grupo
// limiarDist <= 0 usa o corte automatico
int agruparFolhas(const string& diretorio, int limiarSeg, double limiarDist) {
    if (!filesystem::exists(diretorio)) {
        cout << "Diretorio '" << diretorio << "' nao encontrado" << endl;
        return 1;
    }
    filesystem::create_directories("saida");

    cout << "Segmentando e descrevendo as folhas..." << endl;
    vector<string> fotos;
    vector<FolhaAg> folhas;
    coletarFolhas(diretorio, limiarSeg, fotos, folhas);

    int n = (int)folhas.size();
    if (n < 2) {
        cout << "Folhas insuficientes para agrupar (" << n << ")" << endl;
        return 1;
    }
    cout << n << " folhas em " << fotos.size() << " fotos" << endl;

    vector<double> pesos = padronizarForma(folhas);

    vector<vector<double>> d0(n, vector<double>(n, 0.0));
    vector<int> fotoDe(n);
    for (int i = 0; i < n; i++) {
        fotoDe[i] = folhas[i].foto;
        for (int j = i + 1; j < n; j++) {
            d0[i][j] = d0[j][i] = distanciaForma(folhas[i], folhas[j], pesos);
        }
    }

    vector<Fusao> fusoes = agruparHierarquico(d0, fotoDe);
    int M = (int)fusoes.size();
    int piso = n - M;   // menor numero de grupos possivel (por causa da restricao da mesma foto)

    bool automatico = limiarDist <= 0;
    double limiar = automatico ? escolherLimiarAutomatico(fusoes, n) : limiarDist;

    // diagnostico: quantos grupos resultam de cada corte
    cout << "\nDiagnostico (grupos restantes <- distancia da fusao que os produziu):" << endl;
    for (int k = piso; k <= min(n, piso + 25); k++) {
        int m = n - k - 1;
        if (m < 0 || m >= M) continue;
        cout << "  " << setw(4) << k << " grupos  <-  " << fixed << setprecision(3) << fusoes[m].dist << endl;
    }
    cout << "Procure um salto grande: abaixo dele as fusoes sao 'mesma folha em outra foto';"
         << " acima, folhas diferentes." << endl;

    // aplica o corte
    vector<int> pai(n);
    for (int i = 0; i < n; i++) pai[i] = i;
    for (int m = 0; m < M; m++) {
        if (fusoes[m].dist <= limiar) pai[acharRaiz(pai, fusoes[m].b)] = acharRaiz(pai, fusoes[m].a);
    }

    map<int, vector<int>> porRaiz;
    for (int i = 0; i < n; i++) porRaiz[acharRaiz(pai, i)].push_back(i);
    vector<vector<int>> grupos;
    for (auto& par : porRaiz) grupos.push_back(par.second);
    stable_sort(grupos.begin(), grupos.end(), [](const vector<int>& a, const vector<int>& b) {
        return a.size() > b.size();
    });
    int G = (int)grupos.size();

    cout << "\nLimiar de distancia: " << fixed << setprecision(3) << limiar
         << (automatico ? " (automatico)" : " (--dist)") << " -> " << G << " grupos" << endl;
    if (G > 40) cout << "Atencao: muitos grupos. Se forem a mesma folha fisica, aumente --dist." << endl;
    if (G <= piso + 1) cout << "Atencao: poucos grupos (perto do minimo " << piso << "). Se juntou folhas diferentes, diminua --dist." << endl;

    vector<int> grupoDe(n, 0);
    for (int g = 0; g < G; g++) {
        for (int i : grupos[g]) grupoDe[i] = g + 1;
    }

    // grupos.csv
    {
        ofstream f("saida/grupos.csv");
        f << "arquivo;indice;grupo\n";
        for (int i = 0; i < n; i++) f << folhas[i].arquivo << ";" << folhas[i].indice << ";" << grupoDe[i] << "\n";
    }

    // especies_grupos.csv + folhas de contato + resumo na tela
    ofstream fe("saida/especies_grupos.csv");
    fe << "# Preencha a coluna 'especie' de cada grupo (Folhado, Araca, Quaresmeira, Pessegueiro, Coleus, Uva do mato).\n";
    fe << "# Confira em saida/grupo_NN.bmp: cada miniatura e a MESMA folha numa foto (texto = fim do nome da foto + L + numero da folha).\n";
    fe << "# diametro = maior distancia entre duas folhas do grupo (grande = grupo suspeito).\n";
    fe << "grupo;especie;n_folhas;n_fotos;diametro\n";

    cout << "\n grupo  folhas  fotos  diametro" << endl;
    for (int g = 0; g < G; g++) {
        vector<int>& membros = grupos[g];

        set<int> fotosDoGrupo;
        double diametro = 0;
        for (size_t a = 0; a < membros.size(); a++) {
            fotosDoGrupo.insert(folhas[membros[a]].foto);
            for (size_t b = a + 1; b < membros.size(); b++) diametro = max(diametro, d0[membros[a]][membros[b]]);
        }

        ostringstream diam;
        diam << fixed << setprecision(3) << diametro;
        fe << (g + 1) << ";;" << membros.size() << ";" << fotosDoGrupo.size() << ";" << diam.str() << "\n";
        cout << setw(6) << (g + 1) << setw(8) << membros.size() << setw(7) << fotosDoGrupo.size()
             << setw(10) << diam.str() << endl;

        string caminho = "saida/grupo_" + numeroComDoisDigitos(g + 1) + ".bmp";
        if (!salvarFolhaDeContato(folhas, membros, caminho)) cout << "Erro salvamento de imagem " << caminho << endl;
    }

    cout << "\nGerado: saida/grupos.csv, saida/especies_grupos.csv e " << G << " folha(s) de contato saida/grupo_NN.bmp" << endl;
    cout << "Proximos passos:" << endl;
    cout << "  1. abra cada saida/grupo_NN.bmp e decida a especie do grupo;" << endl;
    cout << "  2. preencha a coluna 'especie' de saida/especies_grupos.csv;" << endl;
    cout << "  3. ./main --aplicar-grupos          (gera rotulos_grupos.csv)" << endl;
    cout << "  4. ./main --treinar rotulos_grupos.csv" << endl;
    return 0;
}

// junta saida/grupos.csv (arquivo;indice;grupo) com saida/especies_grupos.csv
// (grupo;especie;...) e grava rotulos_grupos.csv (arquivo;indice;especie;grupo)
int aplicarEspeciesDosGrupos(const string& csvGrupos, const string& csvEspecies, const string& saida) {
    ifstream fe(csvEspecies);
    if (!fe) {
        cout << "Nao foi possivel abrir " << csvEspecies << endl;
        return 1;
    }

    map<int, int> especiePorGrupo;
    set<int> semEspecie;
    string linha;
    while (getline(fe, linha)) {
        if (!linha.empty() && linha.back() == '\r') linha.pop_back();
        if (linha.empty() || linha[0] == '#') continue;
        for (char& ch : linha) if (ch == ',') ch = ';';
        stringstream ss(linha);
        string g, e;
        getline(ss, g, ';');
        getline(ss, e, ';');
        g = cortarEspacos(g);
        e = cortarEspacos(e);
        if (!soDigitos(g)) continue;   // cabecalho ou linha estranha
        int grupo = atoi(g.c_str());
        if (e.empty()) {
            semEspecie.insert(grupo);
            continue;
        }
        int especie = indiceEspecie(e);
        if (especie < 0) {
            cout << "Aviso: especie desconhecida '" << e << "' no grupo " << grupo << " (grupo ignorado)" << endl;
            semEspecie.insert(grupo);
            continue;
        }
        especiePorGrupo[grupo] = especie;
    }

    ifstream fg(csvGrupos);
    if (!fg) {
        cout << "Nao foi possivel abrir " << csvGrupos << " (rode ./main --agrupar antes)" << endl;
        return 1;
    }

    ofstream fs_saida(saida);
    fs_saida << "# gerado por --aplicar-grupos: arquivo;indice;especie;grupo\n";
    fs_saida << "arquivo;indice;especie;grupo\n";

    int escritas = 0, puladas = 0;
    map<int, set<int>> gruposPorEspecie;
    while (getline(fg, linha)) {
        if (!linha.empty() && linha.back() == '\r') linha.pop_back();
        if (linha.empty() || linha[0] == '#') continue;
        stringstream ss(linha);
        string arquivo, indice, grupoTxt;
        getline(ss, arquivo, ';');
        getline(ss, indice, ';');
        getline(ss, grupoTxt, ';');
        arquivo = cortarEspacos(arquivo);
        indice = cortarEspacos(indice);
        grupoTxt = cortarEspacos(grupoTxt);
        if (!soDigitos(indice) || !soDigitos(grupoTxt)) continue;   // cabecalho

        int grupo = atoi(grupoTxt.c_str());
        auto it = especiePorGrupo.find(grupo);
        if (it == especiePorGrupo.end()) {
            puladas++;
            continue;
        }
        fs_saida << arquivo << ";" << indice << ";" << NOMES_ESPECIES[it->second] << ";" << grupo << "\n";
        gruposPorEspecie[it->second].insert(grupo);
        escritas++;
    }

    cout << escritas << " folhas rotuladas em " << especiePorGrupo.size() << " grupos -> " << saida << endl;
    if (puladas > 0) {
        cout << "Aviso: " << puladas << " folha(s) ficaram sem rotulo porque o grupo nao tem especie (grupos:";
        for (int g : semEspecie) cout << " " << g;
        cout << ")" << endl;
    }
    for (int e = 0; e < N_ESPECIES; e++) {
        int qtd = (int)gruposPorEspecie[e].size();
        if (qtd == 0) {
            cout << "Aviso: nenhum grupo de " << NOMES_ESPECIES[e] << endl;
        } else if (qtd == 1) {
            cout << "Aviso: so ha 1 grupo de " << NOMES_ESPECIES[e]
                 << "; no leave-one-group-out essa especie nunca tera exemplo no treino e sera errada por construcao" << endl;
        }
    }
    cout << "Proximo passo: ./main --treinar " << saida << endl;
    return escritas > 0 ? 0 : 1;
}
