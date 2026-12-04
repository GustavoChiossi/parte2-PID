// main.cpp
// Ponto de entrada: lê os argumentos e escolhe o modo de execução (uma imagem, lote,
// treino, agrupamento ou aplicação dos grupos). Desenha e salva os resultados.
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
// os demais arquivos são incluídos aqui (só o main.cpp é compilado);
// a ordem importa, pois cada arquivo usa estruturas e funções dos anteriores
#include "pipeline.cpp"
#include "imagem.cpp"
#include "descritores.cpp"
#include "desenho.cpp"
#include "reconhecimento.cpp"
#include "agrupamento.cpp"
#include "rna.cpp"
#include "classificador.cpp"

using namespace std;

namespace fs = filesystem;

// nome da espécie (ou só a numeração, se ainda não há modelo treinado)
string nomeEspecie(int especie) {
    return especie >= 0 ? NOMES_ESPECIES[especie] : "?";
}

// texto escrito sobre a folha: número (a partir de 1) + espécie em maiúsculas sem acento
string textoRotulo(int indiceFolha, int especie) {
    string texto = to_string(indiceFolha + 1);
    if (especie >= 0) {
        texto += string(" ") + NOMES_ASCII[especie];
    }
    return texto;
}

// centro de massa da folha (média das coordenadas dos pixels), onde o rótulo é escrito
Ponto centroide(Folha& folha) {
    double somaX = 0, somaY = 0;
    for (int i = 0; i < (int)folha.pixels.size(); i++) {
        somaX += folha.pixels[i].x;
        somaY += folha.pixels[i].y;
    }
    int n = max(1, (int)folha.pixels.size());
    return {(int)(somaX / n), (int)(somaY / n)};
}

// salvamento de uma cópia da imagem original com as fronteiras desenhadas
// e o número + espécie escritos sobre cada folha
void salvarResultado(ImagemRGB& imagemOriginal, Reconhecimento& reconhecimento, string nomeBase) {
    ImagemRGB imagemFinal = imagemOriginal;
    vector<Folha>& folhas = reconhecimento.analise.folhas;
    vector<Rotulo> rotulos;

    // desenha a fronteira de cada folha detectada
    for (int indiceFolha = 0; indiceFolha < (int)folhas.size(); indiceFolha++) {
        pintarFronteira(imagemFinal, folhas[indiceFolha].contornoMorfologico);
        Ponto centro = centroide(folhas[indiceFolha]);
        rotulos.push_back({textoRotulo(indiceFolha, reconhecimento.especies[indiceFolha]), centro.x, centro.y});
    }
    escreverRotulos(imagemFinal, rotulos);

    string caminhoSaida = "saida/" + nomeBase + "_fronteira.bmp";
    if (!salvarImagem(caminhoSaida, imagemFinal)) {
        cout << "Erro salvamento de imagem " << caminhoSaida << endl;
    }
}

// processamento em sequencia das imagens presentes no diretorio "imagens" (modo --lote)
int rodarLote(int limiar, Classificador& classificador) {
    vector<fs::path> caminhosImagens;

    // localização + normalização da extensão (maisculas e minusculas)
    for (auto& entrada : fs::directory_iterator("imagens")) {
        string extensao = entrada.path().extension().string();
        for (int indice = 0; indice < (int)extensao.size(); indice++) {
            extensao[indice] = (char)tolower((unsigned char)extensao[indice]);
        }
        if (extensao == ".bmp") {
            caminhosImagens.push_back(entrada.path());
        }
    }

    // ordenação dos caminhos para manter uma ordem previsível de processamento
    sort(caminhosImagens.begin(), caminhosImagens.end());

    // criação arquivo CSV para armazenamento dos resultados
    fs::create_directories("saida");
    ofstream csv("saida/resultados.csv");
    csv << "arquivo;n_folhas;especie(pixels_fronteira)_por_folha\n";

    for (int indiceImagem = 0; indiceImagem < (int)caminhosImagens.size(); indiceImagem++) {
        ImagemRGB imagem;
        if (!abrirImagem(caminhosImagens[indiceImagem].string(), imagem)) {
            cout << "Erro abertura imagem " << caminhosImagens[indiceImagem] << endl;
            continue;
        }

        // execução da análise + reconhecimento na imagem
        Reconhecimento reconhecimento = reconhecerImagem(imagem, limiar, classificador);
        vector<Folha>& folhas = reconhecimento.analise.folhas;

        csv << caminhosImagens[indiceImagem].filename().string() << ";" << folhas.size();
        cout << caminhosImagens[indiceImagem].filename().string() << ": " << folhas.size() << " folha(s) |";

        // registra e exibe a espécie e a quantidade de pixels da fronteira de cada folha
        for (int indiceFolha = 0; indiceFolha < (int)folhas.size(); indiceFolha++) {
            size_t quantidadePixels = folhas[indiceFolha].contornoMorfologico.size();
            string nome = nomeEspecie(reconhecimento.especies[indiceFolha]);
            csv << ";" << nome << "(" << quantidadePixels << ")";
            cout << " " << nome << "(" << quantidadePixels << ")";
        }

        csv << "\n";
        cout << endl;

        // salvamento da imagem com as fronteiras contornadas
        salvarResultado(imagem, reconhecimento, caminhosImagens[indiceImagem].stem().string());
    }

    cout << "Tabela salva em saida/resultados.csv" << endl;
    return 0;
}

// lê os argumentos e executa o modo escolhido (sem argumentos de modo: analisa uma imagem)
int main(int argc, char** argv) {
    string caminhoImagem;
    string caminhoModeloRna = "modelo_rna.txt";
    string caminhoRotulos = "rotulos_grupos.csv";
    int limiar = 128;
    bool execucaoLote = false;
    bool treinar = false;
    bool agrupar = false;
    bool aplicarGrupos = false;
    double limiarDist = 0;   // 0 = corte automatico do agrupamento
    string caminhoEspeciesGrupos = "saida/especies_grupos.csv";

    // interpretação dos argumentos passados na execução do código
    for (int indiceArgumento = 1; indiceArgumento < argc; indiceArgumento++) {
        string argumento = argv[indiceArgumento];

        if (argumento == "--lote") {
            execucaoLote = true;
        }
        else if (argumento == "--treinar") {
            treinar = true;
            // caminho do CSV opcional logo após a opção
            if (indiceArgumento + 1 < argc && argv[indiceArgumento + 1][0] != '-') {
                caminhoRotulos = argv[++indiceArgumento];
            }
        }
        else if (argumento == "--agrupar") {
            agrupar = true;
        }
        else if (argumento == "--dist" && indiceArgumento + 1 < argc) {
            limiarDist = atof(argv[++indiceArgumento]);
        }
        else if (argumento == "--aplicar-grupos") {
            aplicarGrupos = true;
            if (indiceArgumento + 1 < argc && argv[indiceArgumento + 1][0] != '-') {
                caminhoEspeciesGrupos = argv[++indiceArgumento];
            }
        }
        else if (argumento == "--modelo-rna" && indiceArgumento + 1 < argc) {
            caminhoModeloRna = argv[++indiceArgumento];
        }
        else if (argumento == "-t" && indiceArgumento + 1 < argc) {
            limiar = atoi(argv[++indiceArgumento]);
        }
        else {
            // qualquer outro argumento é o caminho da imagem
            caminhoImagem = argumento;
        }
    }

    fs::create_directories("saida");

    // treino: lê o CSV de rótulos + imagens/ e grava modelo_rna.txt
    if (treinar) {
        return treinarEAvaliar(caminhoRotulos, "imagens", caminhoModeloRna, limiar);
    }

    // grupos -> rotulos: junta saida/grupos.csv com as especies preenchidas e grava rotulos_grupos.csv
    if (aplicarGrupos) {
        return aplicarEspeciesDosGrupos("saida/grupos.csv", caminhoEspeciesGrupos, "rotulos_grupos.csv");
    }

    Classificador classificador = carregarClassificador(caminhoModeloRna);
    if (!classificador.valido()) {
        cout << "Aviso: nenhum modelo encontrado ('" << caminhoModeloRna << "'); as folhas serao apenas numeradas." << endl;
        cout << "Execute  ./main --treinar  para gerar o modelo a partir de rotulos_grupos.csv." << endl;
    } else {
        cout << "Classificador: " << classificador.nome() << endl;
    }

    // agrupamento das folhas fisicas entre as fotos (rotulagem por grupo)
    if (agrupar) {
        return agruparFolhas("imagens", limiar, limiarDist);
    }

    if (execucaoLote) {
        return rodarLote(limiar, classificador);
    }

    // modo de uma imagem: pede o caminho se não foi passado
    if (caminhoImagem == "") {
        cout << "Caminho da imagem: ";
        getline(cin, caminhoImagem);
    }

    ImagemRGB imagemOriginal;

    if (!abrirImagem(caminhoImagem, imagemOriginal)) {
        cout << "Erro na abertura da imagem " << caminhoImagem << endl;
        return 1;
    }

    // execução da detecção + reconhecimento + quantidade de folhas
    Reconhecimento reconhecimento = reconhecerImagem(imagemOriginal, limiar, classificador);
    vector<Folha>& folhas = reconhecimento.analise.folhas;
    int quantidadeFolhas = (int)folhas.size();

    cout << "Imagem: " << caminhoImagem << " (" << imagemOriginal.largura << "x" << imagemOriginal.altura << ")" << endl;
    cout << "Limiar usado: " << reconhecimento.analise.limiarUsado << endl;
    cout << "Folhas encontradas: " << quantidadeFolhas << endl;

    // exibição de cada folha por vez, Enter para avançar
    for (int indiceFolha = 0; indiceFolha < quantidadeFolhas; indiceFolha++) {
        Folha& folha = folhas[indiceFolha];
        int especie = reconhecimento.especies[indiceFolha];
        ImagemRGB imagemVisualizacao = imagemOriginal;

        pintarFronteira(imagemVisualizacao, folha.contornoMorfologico);
        Ponto centro = centroide(folha);
        vector<Rotulo> rotulo = {{textoRotulo(indiceFolha, especie), centro.x, centro.y}};
        escreverRotulos(imagemVisualizacao, rotulo);

        cout << "  Folha " << (indiceFolha + 1) << ": " << nomeEspecie(especie);
        if (especie >= 0) {
            cout << " (confianca " << (int)(reconhecimento.confianca[indiceFolha] * 100) << "%)";
        }
        cout << " | " << folha.contornoMorfologico.size() << " pixels de fronteira";
        cout << " | seguidor: " << folha.fronteira.size();
        cout << " | area: " << folha.area << endl;

        string tituloJanela = "Folha " + to_string(indiceFolha + 1) + " de " + to_string(quantidadeFolhas) + " - " + nomeEspecie(especie) + " - fronteira: " + to_string(folha.contornoMorfologico.size()) + " pixels";

        // Esc para a exibição
        if (!exibir(imagemVisualizacao, tituloJanela)) {
            break;
        }
    }

    fecharJanelas();

    // nenhuma componente com tamanho suficiente foi detectada
    if (quantidadeFolhas == 0) {
        cout << "Nenhuma folha detectada" << endl;
    }

    // salvamento da imagem final com todas as fronteiras no diretorio "saida"
    salvarResultado(imagemOriginal, reconhecimento, fs::path(caminhoImagem).stem().string());
    return 0;
}
