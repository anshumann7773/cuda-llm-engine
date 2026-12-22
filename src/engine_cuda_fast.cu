// The optimised engine for one text.
#include "fast_engine.h"

template <class Format>
void start(const ModelFile& file, const Options& options) {
    FastEngine<Format> engine(file, options.max_tokens(), int(options.prompt.size()),
                              options["--launches"] == "one", options.number("--profile"));
    run(engine, options);
    engine.profiler.print();
}

int main(int argc, char** argv) {
    const Options options(argc, argv, {{"--weights", "int8"}, {"--launches", "one"}, {"--profile", "0"}});
    const std::string weights = options["--weights"], launches = options["--launches"];
    if (launches != "one" && launches != "many") fail("--launches has to be one or many");
    const ModelFile file = load_model(options.model);
    if (weights == "f32") start<Float32>(file, options);
    else if (weights == "bf16") start<BFloat16>(file, options);
    else if (weights == "int8") start<Int8>(file, options);
    else fail("--weights has to be f32, bf16 or int8");
}
