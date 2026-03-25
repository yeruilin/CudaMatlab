-- xmake project -a x64 -k vsxmake ./build
set_project("test_LCT")
set_version("2.3")
set_xmakever("2.6.9")
set_languages("cxx17")

add_rules("mode.debug", "mode.release")

add_requires("cuda",{configs = {utils = {"cublas", "cufft"}}})
add_requires("cnpy")

target("move_data")
    set_kind("phony")
    after_build(function (target)
        os.mkdir(path.join(target:targetdir(), "data"))
        os.cp("data/*.npy", path.join(target:targetdir(), "data"))
    end)
    after_install(function (target)
        os.mkdir(path.join(target:installdir(), "data"))
        os.cp("data/*.npy", path.join(target:installdir(), "data"))
    end)
    after_clean(function (target)
        os.rm(path.join(target:targetdir(), "data"))
    end)

target("MatCuda")
    set_kind("binary")
    set_default(true)
    add_deps("move_data")

    add_packages("cuda",{public=true})
    add_packages("cnpy",{ public = true })

    add_includedirs("src", { public = true })

    add_includedirs("src/openmatlab", { public = true })
    add_headerfiles("src/openmatlab/**.h","src/openmatlab/**.cuh","src/openmatlab/**.hpp","src/openmatlab/**.inl")

    add_headerfiles("src/*.cuh")
    add_files("src/*.cpp","src/*.cu")
