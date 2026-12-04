// main.cpp
// Ponto de entrada. Lê os argumentos e escolhe o modo de execução (uma imagem, lote,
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

// texto escrito sobre a folha, com o número (a partir de 1) e a espécie em maiúsculas sem acento
string textoRotulo(int indice_folha, int especie) {
    string texto = to_string(indice_folha + 1);
    if (especie >= 0) {
        texto += string(" ") + NOMES_ASCII[especie];
    }
    return texto;
}

// centro de massa da folha (média das coordenadas dos pixels), onde o rótulo é escrito
Ponto centroide(Folha& folha) {
    double soma_x = 0, soma_y = 0;
    for (int i = 0; i < (int)folha.pixels.size(); i++) {
        soma_x += folha.pixels[i].x;
        soma_y += folha.pixels[i].y;
    }
    int quantidade = max(1, (int)folha.pixels.size());
    return {(int)(soma_x / quantidade), (int)(soma_y / quantidade)};
}

// salvamento de uma cópia da imagem original com as fronteiras desenhadas
// e o número + espécie escritos sobre cada folha
void salvarResultado(ImagemRGB& imagem_original, Reconhecimento& reconhecimento, string nome_base) {
    ImagemRGB imagem_final = imagem_original;
    vector<Folha>& folhas = reconhecimento.analise.folhas;
    vector<Rotulo> rotulos;

    // desenha a fronteira de cada folha detectada
    for (int indice_folha = 0; indice_folha < (int)folhas.size(); indice_folha++) {
        pintarFronteira(imagem_final, folhas[indice_folha].contornoMorfologico);
        Ponto centro = centroide(folhas[indice_folha]);
        rotulos.push_back({textoRotulo(indice_folha, reconhecimento.especies[indice_folha]), centro.x, centro.y});
    }
    escreverRotulos(imagem_final, rotulos);

    string caminho_saida = "saida/" + nome_base + "_fronteira.bmp";
    if (!salvarImagem(caminho_saida, imagem_final)) {
        cout << "Erro salvamento de imagem " << caminho_saida << endl;
    }
}

// processamento em sequencia das imagens presentes no diretorio "imagens" (modo --lote)
int rodarLote(int limiar, Classificador& classificador) {
    vector<fs::path> caminhos_imagens;

    // localização + normalização da extensão (maisculas e minusculas)
    for (auto& entrada : fs::directory_iterator("imagens")) {
        string extensao = entrada.path().extension().string();
        for (int indice = 0; indice < (int)extensao.size(); indice++) {
            extensao[indice] = (char)tolower((unsigned char)extensao[indice]);
        }
        if (extensao == ".bmp") {
            caminhos_imagens.push_back(entrada.path());
        }
    }

    // ordenação dos caminhos para manter uma ordem previsível de processamento
    sort(caminhos_imagens.begin(), caminhos_imagens.end());

    // criação arquivo CSV para armazenamento dos resultados
    fs::create_directories("saida");
    ofstream csv("saida/resultados.csv");
    csv << "arquivo;n_folhas;especie(pixels_fronteira)_por_folha\n";

    for (int indice_imagem = 0; indice_imagem < (int)caminhos_imagens.size(); indice_imagem++) {
        ImagemRGB imagem;
        if (!abrirImagem(caminhos_imagens[indice_imagem].string(), imagem)) {
            cout << "Erro abertura imagem " << caminhos_imagens[indice_imagem] << endl;
            continue;
        }

        // execução da análise + reconhecimento na imagem
        Reconhecimento reconhecimento = reconhecerImagem(imagem, limiar, classificador);
        vector<Folha>& folhas = reconhecimento.analise.folhas;

        csv << caminhos_imagens[indice_imagem].filename().string() << ";" << folhas.size();
        cout << caminhos_imagens[indice_imagem].filename().string() << ": " << folhas.size() << " folha(s) |";

        // registra e exibe a espécie e a quantidade de pixels da fronteira de cada folha
        for (int indice_folha = 0; indice_folha < (int)folhas.size(); indice_folha++) {
            size_t quantidade_pixels = folhas[indice_folha].contornoMorfologico.size();
            string nome = nomeEspecie(reconhecimento.especies[indice_folha]);
            csv << ";" << nome << "(" << quantidade_pixels << ")";
            cout << " " << nome << "(" << quantidade_pixels << ")";
        }

        csv << "\n";
        cout << endl;

        // salvamento da imagem com as fronteiras contornadas
        salvarResultado(imagem, reconhecimento, caminhos_imagens[indice_imagem].stem().string());
    }

    cout << "Tabela salva em saida/resultados.csv" << endl;
    return 0;
}

// lê os argumentos e executa o modo escolhido (sem argumentos de modo, analisa uma imagem)
int main(int argc, char** argv) {
    string caminho_imagem;
    string caminho_modelo_rna = "modelo_rna.txt";
    string caminho_rotulos = "rotulos_grupos.csv";
    int limiar = 128;
    bool execucao_lote = false;
    bool treinar = false;
    bool agrupar = false;
    bool aplicar_grupos = false;
    double limiar_distancia = 0;   // 0 = corte automatico do agrupamento
    string caminho_especies_grupos = "saida/especies_grupos.csv";

    // interpretação dos argumentos passados na execução do código
    for (int indice_argumento = 1; indice_argumento < argc; indice_argumento++) {
        string argumento = argv[indice_argumento];

        if (argumento == "--lote") {
            execucao_lote = true;
        }
        else if (argumento == "--treinar") {
            treinar = true;
            // caminho do CSV opcional logo após a opção
            if (indice_argumento + 1 < argc && argv[indice_argumento + 1][0] != '-') {
                caminho_rotulos = argv[++indice_argumento];
            }
        }
        else if (argumento == "--agrupar") {
            agrupar = true;
        }
        else if (argumento == "--dist" && indice_argumento + 1 < argc) {
            limiar_distancia = atof(argv[++indice_argumento]);
        }
        else if (argumento == "--aplicar-grupos") {
            aplicar_grupos = true;
            if (indice_argumento + 1 < argc && argv[indice_argumento + 1][0] != '-') {
                caminho_especies_grupos = argv[++indice_argumento];
            }
        }
        else if (argumento == "--modelo-rna" && indice_argumento + 1 < argc) {
            caminho_modelo_rna = argv[++indice_argumento];
        }
        else if (argumento == "-t" && indice_argumento + 1 < argc) {
            limiar = atoi(argv[++indice_argumento]);
        }
        else {
            // qualquer outro argumento é o caminho da imagem
            caminho_imagem = argumento;
        }
    }

    fs::create_directories("saida");

    // treino, lê o CSV de rótulos + imagens/ e grava modelo_rna.txt
    if (treinar) {
        return treinarEAvaliar(caminho_rotulos, "imagens", caminho_modelo_rna, limiar);
    }

    // grupos -> rotulos, junta saida/grupos.csv com as especies preenchidas e grava rotulos_grupos.csv
    if (aplicar_grupos) {
        return aplicarEspeciesDosGrupos("saida/grupos.csv", caminho_especies_grupos, "rotulos_grupos.csv");
    }

    Classificador classificador = carregarClassificador(caminho_modelo_rna);
    if (!classificador.valido()) {
        cout << "Aviso: nenhum modelo encontrado ('" << caminho_modelo_rna << "'); as folhas serao apenas numeradas." << endl;
        cout << "Execute  ./main --treinar  para gerar o modelo a partir de rotulos_grupos.csv." << endl;
    } else {
        cout << "Classificador: " << classificador.nome() << endl;
    }

    // agrupamento das folhas fisicas entre as fotos (rotulagem por grupo)
    if (agrupar) {
        return agruparFolhas("imagens", limiar, limiar_distancia);
    }

    if (execucao_lote) {
        return rodarLote(limiar, classificador);
    }

    // modo de uma imagem, pede o caminho se não foi passado
    if (caminho_imagem == "") {
        cout << "Caminho da imagem: ";
        getline(cin, caminho_imagem);
    }

    ImagemRGB imagem_original;

    if (!abrirImagem(caminho_imagem, imagem_original)) {
        cout << "Erro na abertura da imagem " << caminho_imagem << endl;
        return 1;
    }

    // execução da detecção + reconhecimento + quantidade de folhas
    Reconhecimento reconhecimento = reconhecerImagem(imagem_original, limiar, classificador);
    vector<Folha>& folhas = reconhecimento.analise.folhas;
    int quantidade_folhas = (int)folhas.size();

    cout << "Imagem: " << caminho_imagem << " (" << imagem_original.largura << "x" << imagem_original.altura << ")" << endl;
    cout << "Limiar usado: " << reconhecimento.analise.limiarUsado << endl;
    cout << "Folhas encontradas: " << quantidade_folhas << endl;

    // exibição de cada folha por vez, Enter para avançar
    for (int indice_folha = 0; indice_folha < quantidade_folhas; indice_folha++) {
        Folha& folha = folhas[indice_folha];
        int especie = reconhecimento.especies[indice_folha];
        ImagemRGB imagem_visualizacao = imagem_original;

        pintarFronteira(imagem_visualizacao, folha.contornoMorfologico);
        Ponto centro = centroide(folha);
        vector<Rotulo> rotulo = {{textoRotulo(indice_folha, especie), centro.x, centro.y}};
        escreverRotulos(imagem_visualizacao, rotulo);

        cout << "  Folha " << (indice_folha + 1) << ": " << nomeEspecie(especie);
        if (especie >= 0) {
            cout << " (confianca " << (int)(reconhecimento.confianca[indice_folha] * 100) << "%)";
        }
        cout << " | " << folha.contornoMorfologico.size() << " pixels de fronteira";
        cout << " | seguidor: " << folha.fronteira.size();
        cout << " | area: " << folha.area << endl;

        string titulo_janela = "Folha " + to_string(indice_folha + 1) + " de " + to_string(quantidade_folhas) + " - " + nomeEspecie(especie) + " - fronteira: " + to_string(folha.contornoMorfologico.size()) + " pixels";

        // Esc para a exibição
        if (!exibir(imagem_visualizacao, titulo_janela)) {
            break;
        }
    }

    fecharJanelas();

    // nenhuma componente com tamanho suficiente foi detectada
    if (quantidade_folhas == 0) {
        cout << "Nenhuma folha detectada" << endl;
    }

    // salvamento da imagem final com todas as fronteiras no diretorio "saida"
    salvarResultado(imagem_original, reconhecimento, fs::path(caminho_imagem).stem().string());
    return 0;
}
