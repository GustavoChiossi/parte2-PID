// agrupamento.cpp
// Ferramenta de rotulagem. A mesma folha física aparece em várias fotos; este arquivo junta as
// folhas de formato parecido em grupos (agrupamento hierárquico) para que a espécie seja informada
// uma vez por grupo, e não foto a foto. Gera as folhas de contato saida/grupo_NN.bmp e os CSVs.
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

// uma folha encontrada em alguma foto, com o que o agrupamento precisa dela
struct FolhaAg {
    string arquivo;
    string etiqueta;         // texto da miniatura: ultimos 6 caracteres do nome + " L" + numero da folha
    int foto = 0;            // posicao da foto na ordem alfabetica
    int indice = 0;          // numero da folha na foto (1..n), o mesmo desenhado em saida/*_fronteira.bmp
    vector<double> forma;    // vetor de forma (padronizado em padronizarForma)
    ImagemRGB miniatura;
};

// uma união do agrupamento hierárquico
struct Fusao {
    int a, b; // grupos unidos: o grupo b passa para dentro do a
    double dist;
};

// verdadeiro se o texto não é vazio e tem só dígitos
static bool soDigitos(const string& texto) {
    return !texto.empty() && texto.find_first_not_of("0123456789") == string::npos;
}

// le um CSV separado por ';' e devolve as linhas ja divididas em 3 campos sem espacos
// (linhas vazias ou iniciadas por '#' sao ignoradas)
static vector<vector<string>> lerCsv(istream& entrada, bool aceitarVirgula) {
    vector<vector<string>> linhas;
    string linha;
    while (getline(entrada, linha)) {
        if (!linha.empty() && linha.back() == '\r') {
            linha.pop_back();
        }
        if (linha.empty() || linha[0] == '#') {
            continue;
        }
        if (aceitarVirgula) {
            replace(linha.begin(), linha.end(), ',', ';');
        }

        stringstream leitor(linha);
        vector<string> campos(3);
        for (string& campo : campos) {
            getline(leitor, campo, ';');
            // tira espaços do início e do fim do campo
            size_t inicio = campo.find_first_not_of(" \t\r\n\v\f");
            size_t fim = campo.find_last_not_of(" \t\r\n\v\f");
            if (inicio == string::npos) {
                campo = "";
            } else {
                campo = campo.substr(inicio, fim - inicio + 1);
            }
        }
        linhas.push_back(campos);
    }
    return linhas;
}

// nomes dos arquivos .bmp do diretório, em ordem alfabética
static vector<string> listarBmps(const string& diretorio) {
    vector<string> nomes;
    for (auto& entrada : filesystem::directory_iterator(diretorio)) {
        string extensao = entrada.path().extension().string();
        for (size_t i = 0; i < extensao.size(); i++) {
            extensao[i] = (char)tolower((unsigned char)extensao[i]);
        }
        if (extensao == ".bmp") {
            nomes.push_back(entrada.path().filename().string());
        }
    }
    sort(nomes.begin(), nomes.end());
    return nomes;
}

// Recorta a folha, tira o fundo (branco) e gira para que o eixo principal fique
// na horizontal, com o lado mais fino sempre do mesmo lado (mesma convencao de descritores.cpp)
// assim a mesma folha aparece com a mesma orientacao nas fotos
static ImagemRGB miniaturaAlinhada(ImagemRGB& imagem, Folha& folha, int lado) {
    ImagemRGB saida;
    saida.largura = lado;
    saida.altura = lado;
    saida.dados.assign((size_t)lado * lado * 3, 255);

    vector<Ponto>& px = folha.pixels;
    int n = (int)px.size();
    if (n < 10) {
        return saida;
    }

    // centroide e caixa envolvente
    double cx = 0, cy = 0;
    int xmin = px[0].x, xmax = px[0].x, ymin = px[0].y, ymax = px[0].y;
    for (int i = 0; i < n; i++) {
        cx += px[i].x;
        cy += px[i].y;
        xmin = min(xmin, px[i].x);
        xmax = max(xmax, px[i].x);
        ymin = min(ymin, px[i].y);
        ymax = max(ymax, px[i].y);
    }
    cx /= n;
    cy /= n;

    // ângulo do eixo principal (momentos de segunda ordem)
    double m20 = 0, m02 = 0, m11 = 0;
    for (int i = 0; i < n; i++) {
        double dx = px[i].x - cx;
        double dy = px[i].y - cy;
        m20 += dx * dx;
        m02 += dy * dy;
        m11 += dx * dy;
    }
    double angulo = 0.5 * atan2(2 * m11, m20 - m02);
    double c = cos(angulo);
    double s = sin(angulo);

    // projeta nos eixos principais (u = maior, v = menor) para achar o lado mais fino
    double assimetria = 0;
    for (Ponto& p : px) {
        double u = (p.x - cx) * c + (p.y - cy) * s;
        assimetria += u * u * u;
    }
    double sinal = 1.0;
    if (assimetria < 0) {
        sinal = -1.0;
    }

    // limites da folha ja alinhada
    double umin = 1e18, umax = -1e18, vmin = 1e18, vmax = -1e18;
    for (Ponto& p : px) {
        double u = ((p.x - cx) * c + (p.y - cy) * s) * sinal;
        double v = -(p.x - cx) * s + (p.y - cy) * c;
        umin = min(umin, u);
        umax = max(umax, u);
        vmin = min(vmin, v);
        vmax = max(vmax, v);
    }
    double comprimento = umax - umin + 1;
    double largura = vmax - vmin + 1;
    double escala = (lado - 8.0) / max(comprimento, largura);  // a folha ocupa a miniatura (4 px de margem)
    double ucentro = (umin + umax) / 2;
    double vcentro = (vmin + vmax) / 2;

    // mascara da folha dentro da caixa envolvente
    int larg = xmax - xmin + 1;
    int alt = ymax - ymin + 1;
    vector<uint8_t> mascara((size_t)larg * alt, 0);
    for (int i = 0; i < n; i++) {
        mascara[(size_t)(px[i].y - ymin) * larg + (px[i].x - xmin)] = 1;
    }

    // mapeamento inverso com 3x3 amostras por pixel de saida (suaviza a reducao):
    // para cada pixel da miniatura, calcula de qual pixel da foto ele vem
    const int SUBAMOSTRAS = 3;
    for (int qy = 0; qy < lado; qy++) {
        for (int qx = 0; qx < lado; qx++) {
            int soma[3] = {0, 0, 0};
            for (int sy = 0; sy < SUBAMOSTRAS; sy++) {
                for (int sx = 0; sx < SUBAMOSTRAS; sx++) {
                    // posição (u, v) do ponto de amostragem na folha alinhada
                    double fx = qx + (sx + 0.5) / SUBAMOSTRAS;
                    double fy = qy + (sy + 0.5) / SUBAMOSTRAS;
                    double uu = (fx - lado / 2.0) / escala + ucentro;
                    double vv = (fy - lado / 2.0) / escala + vcentro;
                    // rotação inversa: volta para as coordenadas (x, y) da foto
                    double ur = uu * sinal;
                    double dx = ur * c - vv * s;
                    double dy = ur * s + vv * c;
                    int xi = (int)lround(cx + dx);
                    int yi = (int)lround(cy + dy);
                    bool dentro = xi >= xmin && xi <= xmax && yi >= ymin && yi <= ymax
                                  && mascara[(size_t)(yi - ymin) * larg + (xi - xmin)];
                    // fora da folha conta como branco
                    if (dentro) {
                        uint8_t* p = imagem.pixel(xi, yi);
                        soma[0] += p[0];
                        soma[1] += p[1];
                        soma[2] += p[2];
                    } else {
                        soma[0] += 255;
                        soma[1] += 255;
                        soma[2] += 255;
                    }
                }
            }
            uint8_t* q = saida.pixel(qx, qy);
            for (int k = 0; k < 3; k++) {
                q[k] = (uint8_t)(soma[k] / (SUBAMOSTRAS * SUBAMOSTRAS));
            }
        }
    }
    return saida;
}

// segmenta cada foto, descreve cada folha e guarda a miniatura (a foto em si e
// descartada em seguida, para economizar memoria)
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

        // últimos 6 caracteres do nome da foto, em maiúsculas (usados na etiqueta)
        string stem = filesystem::path(fotos[f]).stem().string();
        string fim = stem;
        if (fim.size() > 6) {
            fim = fim.substr(fim.size() - 6);
        }
        for (size_t i = 0; i < fim.size(); i++) {
            fim[i] = (char)toupper((unsigned char)fim[i]);
        }

        for (int i = 0; i < (int)analise.folhas.size(); i++) {
            Folha& fo = analise.folhas[i];
            vector<double> d = calcularDescritores(imagem, fo, fundo);

            FolhaAg g;
            g.arquivo = fotos[f];
            g.foto = f;
            g.indice = i + 1;
            g.etiqueta = fim + " L" + to_string(i + 1);

            // so as medidas de forma (sem cor), mais o tamanho relativo da folha
            g.forma.assign(d.begin(), d.begin() + 6 + NB_PERFIL);
            double areaRelativa = (double)fo.pixels.size() / ((double)imagem.largura * imagem.altura);
            g.forma.push_back(log(max(areaRelativa, 1e-9)));

            g.miniatura = miniaturaAlinhada(imagem, fo, AG_LADO_MINIATURA);
            folhas.push_back(move(g));
        }
    }
}

// padroniza cada medida (media 0, desvio 1) e devolve o peso de cada uma
static vector<double> padronizarForma(vector<FolhaAg>& folhas) {
    int n = (int)folhas.size();
    int nf = (int)folhas[0].forma.size();
    vector<double> pesos(nf);

    for (int k = 0; k < nf; k++) {
        double media = 0;
        for (int i = 0; i < n; i++) {
            media += folhas[i].forma[k];
        }
        media /= n;
        double var = 0;
        for (int i = 0; i < n; i++) {
            var += (folhas[i].forma[k] - media) * (folhas[i].forma[k] - media);
        }
        double desvio = sqrt(var / n) + 1e-9;
        for (int i = 0; i < n; i++) {
            folhas[i].forma[k] = (folhas[i].forma[k] - media) / desvio;
        }

        // posições 0..5 = escalares, 6..15 = perfil, 16 = área
        if (k < 6) {
            pesos[k] = AG_PESO_ESCALARES;
        } else if (k < 6 + NB_PERFIL) {
            pesos[k] = AG_PESO_PERFIL;
        } else {
            pesos[k] = AG_PESO_AREA;
        }
    }
    return pesos;
}

// distância euclidiana ponderada entre os vetores de forma de duas folhas
static double distanciaForma(const FolhaAg& a, const FolhaAg& b, const vector<double>& pesos) {
    double soma = 0, total = 0;
    for (int k = 0; k < (int)pesos.size(); k++) {
        double dif = a.forma[k] - b.forma[k];
        soma += pesos[k] * dif * dif;
        total += pesos[k];
    }
    if (total <= 0) {
        return 0;
    }
    return sqrt(soma / total);
}

// une sempre os dois grupos mais proximos (distancia media entre suas folhas)
// folhas da mesma foto nunca ficam juntas. Devolve as unioes em ordem de distancia
static vector<Fusao> agruparHierarquico(const vector<vector<double>>& d0, const vector<int>& fotoDe) {
    int n = (int)d0.size();
    vector<vector<double>> D = d0;
    // pares que não podem ser unidos (têm folhas da mesma foto)
    vector<vector<char>> bloqueado(n, vector<char>(n, 0));
    for (int i = 0; i < n; i++) {
        for (int j = i + 1; j < n; j++) {
            if (fotoDe[i] == fotoDe[j]) {
                bloqueado[i][j] = bloqueado[j][i] = 1;
            }
        }
    }

    vector<int> tamanho(n, 1);
    vector<char> ativo(n, 1);
    vector<Fusao> fusoes;

    while (true) {
        // procura o par de grupos ativos mais próximo que não esteja bloqueado
        int melhorI = -1, melhorJ = -1;
        double melhor = 1e300;
        for (int i = 0; i < n; i++) {
            if (!ativo[i]) {
                continue;
            }
            for (int j = i + 1; j < n; j++) {
                if (!ativo[j] || bloqueado[i][j]) {
                    continue;
                }
                if (D[i][j] < melhor) {
                    melhor = D[i][j];
                    melhorI = i;
                    melhorJ = j;
                }
            }
        }
        if (melhorI < 0) {
            break; // so restam pares bloqueados
        }

        fusoes.push_back({melhorI, melhorJ, melhor});

        // distância do novo grupo aos demais = média ponderada pelos tamanhos
        for (int k = 0; k < n; k++) {
            if (!ativo[k] || k == melhorI || k == melhorJ) {
                continue;
            }
            double novo = (tamanho[melhorI] * D[melhorI][k] + tamanho[melhorJ] * D[melhorJ][k]) / (tamanho[melhorI] + tamanho[melhorJ]);
            D[melhorI][k] = D[k][melhorI] = novo;
            char bloq = bloqueado[melhorI][k] || bloqueado[melhorJ][k];
            bloqueado[melhorI][k] = bloqueado[k][melhorI] = bloq;
        }
        tamanho[melhorI] += tamanho[melhorJ];
        ativo[melhorJ] = 0;
    }
    return fusoes;
}

// corta no maior salto de distancia entre unioes seguidas: antes dele estao as
// repeticoes da mesma folha, depois as folhas diferentes. Sobra no maximo n/2 grupos.
static double escolherLimiarAutomatico(const vector<Fusao>& fusoes, int n) {
    int M = (int)fusoes.size();
    if (M == 0) {
        return 0;
    }
    if (M == 1) {
        return fusoes[0].dist;
    }

    int escolhido = -1;
    double melhorRazao = 0;
    for (int m = 0; m + 1 < M; m++) {
        int restantes = n - m - 1;
        if (restantes > n / 2) {
            continue;
        }
        double razao = fusoes[m + 1].dist / (fusoes[m].dist + 0.05);
        if (razao > melhorRazao) {
            melhorRazao = razao;
            escolhido = m;
        }
    }
    if (escolhido < 0) {
        escolhido = M / 2;
    }
    // limiar no meio do salto escolhido
    return (fusoes[escolhido].dist + fusoes[escolhido + 1].dist) / 2;
}

// aplica as fusoes ate o limiar e devolve os grupos, do maior para o menor
static vector<vector<int>> cortarGrupos(const vector<Fusao>& fusoes, int n, double limiar) {
    vector<vector<int>> membros(n);
    for (int i = 0; i < n; i++) {
        membros[i] = {i};
    }

    for (const Fusao& f : fusoes) {
        if (f.dist > limiar) {
            break;   // as distancias estao em ordem crescente
        }
        membros[f.a].insert(membros[f.a].end(), membros[f.b].begin(), membros[f.b].end());
        membros[f.b].clear();
    }

    vector<vector<int>> grupos;
    for (vector<int>& g : membros) {
        if (g.empty()) {
            continue;
        }
        sort(g.begin(), g.end());
        grupos.push_back(g);
    }
    stable_sort(grupos.begin(), grupos.end(), [](const vector<int>& a, const vector<int>& b) {
        return a.size() > b.size();
    });
    return grupos;
}

// monta uma imagem com as miniaturas de um grupo lado a lado (7 por linha), cada uma com sua etiqueta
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
        // canto superior esquerdo da célula i
        int x0 = AG_MARGEM + (i % AG_POR_LINHA) * celulaL;
        int y0 = AG_MARGEM + (i / AG_POR_LINHA) * celulaA;

        for (int y = 0; y < AG_LADO_MINIATURA + AG_FAIXA_TEXTO; y++) {
            for (int x = 0; x < AG_LADO_MINIATURA; x++) {
                uint8_t* destino = contato.pixel(x0 + x, y0 + y);
                if (y < AG_LADO_MINIATURA) {
                    copy_n(f.miniatura.pixel(x, y), 3, destino);
                } else {
                    fill_n(destino, 3, 50);   // faixa escura do texto
                }
            }
        }
        escreverTexto(contato, f.etiqueta, x0 + AG_LADO_MINIATURA / 2, y0 + AG_LADO_MINIATURA + AG_FAIXA_TEXTO / 2, 3, amarelo);
    }
    return salvarImagem(caminho, contato);
}

// Junta as folhas de formato parecido, para a especie ser informada uma vez por grupo
// limiarDist define o quao diferentes as folhas de um grupo podem ser (0 = automatico)
// (modo --agrupar)
int agruparFolhas(const string& diretorio, int limiarSeg, double limiarDist) {
    if (!filesystem::exists(diretorio)) {
        cout << "Diretorio '" << diretorio << "' nao encontrado" << endl;
        return 1;
    }
    filesystem::create_directories("saida");

    vector<string> fotos;
    vector<FolhaAg> folhas;
    coletarFolhas(diretorio, limiarSeg, fotos, folhas);

    int n = (int)folhas.size();
    if (n < 2) {
        cout << "Folhas insuficientes para agrupar (" << n << ")" << endl;
        return 1;
    }

    vector<double> pesos = padronizarForma(folhas);

    // matriz de distâncias entre todas as folhas
    vector<vector<double>> d0(n, vector<double>(n, 0.0));
    vector<int> fotoDe(n);
    for (int i = 0; i < n; i++) {
        fotoDe[i] = folhas[i].foto;
        for (int j = i + 1; j < n; j++) {
            d0[i][j] = d0[j][i] = distanciaForma(folhas[i], folhas[j], pesos);
        }
    }

    vector<Fusao> fusoes = agruparHierarquico(d0, fotoDe);

    double limiar = limiarDist;
    if (limiarDist <= 0) {
        limiar = escolherLimiarAutomatico(fusoes, n);
    }

    vector<vector<int>> grupos = cortarGrupos(fusoes, n, limiar);
    int G = (int)grupos.size();

    // número do grupo (1..G) de cada folha
    vector<int> grupoDe(n, 0);
    for (int g = 0; g < G; g++) {
        for (int i : grupos[g]) {
            grupoDe[i] = g + 1;
        }
    }

    // bloco próprio para que o arquivo seja fechado (gravado) logo ao final
    {
        ofstream arquivoGrupos("saida/grupos.csv");
        arquivoGrupos << "arquivo;indice;grupo\n";
        for (int i = 0; i < n; i++) {
            arquivoGrupos << folhas[i].arquivo << ";" << folhas[i].indice << ";" << grupoDe[i] << "\n";
        }
    }

    // um grupo por linha (especie em branco) e uma folha de contato por grupo
    ofstream arquivoEspecies("saida/especies_grupos.csv");
    arquivoEspecies << "# Preencha a coluna 'especie' de cada grupo (Folhado, Araca, Quaresmeira, Pessegueiro, Coleus, Uva do mato).\n";
    arquivoEspecies << "# Confira em saida/grupo_NN.bmp: cada miniatura e a MESMA folha numa foto (texto = fim do nome da foto + L + numero da folha).\n";
    arquivoEspecies << "# diametro = maior distancia entre duas folhas do grupo (grande = grupo suspeito).\n";
    arquivoEspecies << "grupo;especie;n_folhas;n_fotos;diametro\n";

    for (int g = 0; g < G; g++) {
        vector<int>& membros = grupos[g];

        set<int> fotosDoGrupo;
        double diametro = 0;
        for (size_t a = 0; a < membros.size(); a++) {
            fotosDoGrupo.insert(folhas[membros[a]].foto);
            for (size_t b = a + 1; b < membros.size(); b++) {
                diametro = max(diametro, d0[membros[a]][membros[b]]);
            }
        }

        ostringstream diam;
        diam << fixed << setprecision(3) << diametro;
        arquivoEspecies << (g + 1) << ";;" << membros.size() << ";" << fotosDoGrupo.size() << ";" << diam.str() << "\n";
        // nome da imagem com 2 dígitos: grupo_01.bmp, grupo_02.bmp...
        string numero = to_string(g + 1);
        if (numero.size() < 2) {
            numero = "0" + numero;
        }
        string caminho = "saida/grupo_" + numero + ".bmp";
        if (!salvarFolhaDeContato(folhas, membros, caminho)) {
            cout << "Erro salvamento de imagem " << caminho << endl;
        }
    }

    cout << G << " grupos gerados em saida/" << endl;
    return 0;
}

// junta saida/grupos.csv (arquivo;indice;grupo) com saida/especies_grupos.csv
// (grupo;especie;...) e grava rotulos_grupos.csv (arquivo;indice;especie;grupo)
// (modo --aplicar-grupos)
int aplicarEspeciesDosGrupos(const string& csvGrupos, const string& csvEspecies, const string& saida) {
    ifstream arquivoEspecies(csvEspecies);
    if (!arquivoEspecies) {
        cout << "Nao foi possivel abrir " << csvEspecies << endl;
        return 1;
    }

    // espécie informada para cada grupo
    map<int, int> especiePorGrupo;
    for (const vector<string>& campos : lerCsv(arquivoEspecies, true)) {
        if (!soDigitos(campos[0])) {
            continue;   // cabecalho ou linha estranha
        }
        int grupo = atoi(campos[0].c_str());
        int especie = indiceEspecie(campos[1]);
        if (especie >= 0) {
            especiePorGrupo[grupo] = especie;
        }
    }

    ifstream arquivoGrupos(csvGrupos);
    if (!arquivoGrupos) {
        cout << "Nao foi possivel abrir " << csvGrupos << " (rode ./main --agrupar antes)" << endl;
        return 1;
    }

    ofstream arquivoSaida(saida);
    arquivoSaida << "# gerado por --aplicar-grupos: arquivo;indice;especie;grupo\n";
    arquivoSaida << "arquivo;indice;especie;grupo\n";

    // cada folha recebe a espécie do seu grupo (grupos sem espécie são pulados)
    int escritas = 0;
    for (const vector<string>& campos : lerCsv(arquivoGrupos, false)) {
        const string& arquivo = campos[0];
        const string& indice = campos[1];
        const string& grupoTxt = campos[2];
        if (!soDigitos(indice) || !soDigitos(grupoTxt)) {
            continue;   // cabecalho
        }

        int grupo = atoi(grupoTxt.c_str());
        auto encontrado = especiePorGrupo.find(grupo);
        if (encontrado == especiePorGrupo.end()) {
            continue;
        }

        arquivoSaida << arquivo << ";" << indice << ";" << NOMES_ESPECIES[encontrado->second] << ";" << grupo << "\n";
        escritas++;
    }

    cout << escritas << " folhas rotuladas em " << especiePorGrupo.size() << " grupos -> " << saida << endl;
    if (escritas == 0) {
        return 1;
    }
    return 0;
}
