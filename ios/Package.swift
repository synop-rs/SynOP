// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "SynOP",
    platforms: [
        .iOS(.v15),
        .macOS(.v13),
    ],
    products: [
        .library(
            name: "SynOPFFI",
            targets: ["SynOPFFI"]
        ),
    ],
    targets: [
        .binaryTarget(
            name: "SynOPFFI",
            path: "build/SynOPFFI.xcframework"
        ),
    ]
)
