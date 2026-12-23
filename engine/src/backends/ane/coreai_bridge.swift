// Core AI (macOS 27) driven from C++ through coreai_bridge.h. One object file of libsydrix.a,
// built by the swiftc rule in engine/CMakeLists.txt; CoreAI is linked weakly, so the engine still
// starts on a macOS without it (coreai_available() is then false).
//
// The caller's page-aligned surfaces are wrapped in Metal buffers without a copy; Core AI reads
// the input and writes the result into them. `encode` has returned with the output complete in
// every call measured, but the API promises only that the work is ordered on the stream, so run()
// also waits for the stream's queue to drain.

import CoreAI
import Foundation
import Metal

private func fail(_ message: UnsafeMutablePointer<CChar>?, _ length: UInt32, _ what: String) {
  guard let message, length > 0 else { return }
  let bytes = Array(what.utf8.prefix(Int(length) - 1))
  for (i, byte) in bytes.enumerated() { message[i] = CChar(bitPattern: byte) }
  message[bytes.count] = 0
}

@available(macOS 27.0, *)
final class Handle {
  let functions: [InferenceFunction]
  let queue: any MTLCommandQueue
  let stream: ComputeStream
  let inputs: [InferenceFunction.AsyncValue]
  let outputs: [any MTLBuffer]
  let shape: [Int]
  let strides: [Int]

  init(
    functions: [InferenceFunction], queue: any MTLCommandQueue,
    inputs: [InferenceFunction.AsyncValue], outputs: [any MTLBuffer], shape: [Int], strides: [Int]
  ) {
    self.functions = functions
    self.queue = queue
    self.stream = ComputeStream(commandQueue: queue)
    self.inputs = inputs
    self.outputs = outputs
    self.shape = shape
    self.strides = strides
  }

  func run(_ index: Int, _ slot: Int) throws {
    var output = InferenceFunction.AsyncMutableValue(
      unsafeBuffer: outputs[slot], scalarType: .float16, shape: shape, strides: strides)
    var views = InferenceFunction.AsyncMutableViews()
    views.insert(&output, for: "y")
    _ = try functions[index].encode(inputs: ["x": inputs[slot]], outputViews: views, to: stream)
    let barrier = queue.makeCommandBuffer()!
    barrier.commit()
    barrier.waitUntilCompleted()
  }
}

// Runs an async body to completion from a synchronous C entry point.
private final class Outcome<V>: @unchecked Sendable { var result: Result<V, Error>? }

private func blocking<T>(_ body: @escaping () async throws -> T) throws -> T {
  let box = Outcome<T>()
  let done = DispatchSemaphore(value: 0)
  Task.detached {
    do { box.result = .success(try await body()) } catch { box.result = .failure(error) }
    done.signal()
  }
  done.wait()
  return try box.result!.get()
}

@_cdecl("sydrix_coreai_available")
public func sydrix_coreai_available() -> Int32 {
  if #available(macOS 27.0, *) {
    return ComputeUnitKind.availableKinds.contains(.neuralEngine) ? 1 : 0
  }
  return 0
}

@_cdecl("sydrix_coreai_architecture")
public func sydrix_coreai_architecture(
  _ out: UnsafeMutablePointer<CChar>?, _ length: UInt32
) -> Int32 {
  guard #available(macOS 27.0, *) else { return 1 }
  fail(out, length, AIModel.deviceArchitectureName)
  return 0
}

@_cdecl("sydrix_coreai_open")
public func sydrix_coreai_open(
  _ graphs: UnsafePointer<UnsafePointer<CChar>?>, _ nGraphs: UInt32, _ channels: UInt32,
  _ tokens: UInt32, _ stride: UInt32, _ slots: UInt32,
  _ inputs: UnsafePointer<UnsafeMutableRawPointer?>,
  _ outputs: UnsafePointer<UnsafeMutableRawPointer?>, _ bytes: UInt64,
  _ message: UnsafeMutablePointer<CChar>?, _ messageLength: UInt32
) -> OpaquePointer? {
  guard #available(macOS 27.0, *) else {
    fail(message, messageLength, "Core AI needs macOS 27")
    return nil
  }
  guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
    fail(message, messageLength, "Core AI: no Metal device")
    return nil
  }
  let urls = (0..<Int(nGraphs)).map {
    URL(fileURLWithPath: String(cString: graphs[$0]!), isDirectory: true)
  }
  let shape = [1, Int(channels), 1, Int(tokens)]
  let strides = [Int(channels) * Int(stride), Int(stride), Int(stride), 1]
  func wrap(_ p: UnsafeMutableRawPointer?) -> any MTLBuffer {
    device.makeBuffer(
      bytesNoCopy: p!, length: Int(bytes), options: .storageModeShared, deallocator: nil)!
  }
  do {
    let options = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
    let functions: [InferenceFunction] = try blocking {
      var out: [InferenceFunction] = []
      for url in urls {
        let model = try await AIModel(contentsOf: url, options: options)
        guard let function = try model.loadFunction(named: "main") else {
          throw NSError(
            domain: "coreai", code: 1,
            userInfo: [NSLocalizedDescriptionKey: "no function main in \(url.lastPathComponent)"])
        }
        out.append(function)
      }
      return out
    }
    let ins = (0..<Int(slots)).map {
      InferenceFunction.AsyncValue(
        unsafeBuffer: wrap(inputs[$0]), scalarType: .float16, shape: shape, strides: strides)
    }
    let outs = (0..<Int(slots)).map { wrap(outputs[$0]) }
    let handle = Handle(
      functions: functions, queue: queue, inputs: ins, outputs: outs, shape: shape,
      strides: strides)
    return OpaquePointer(Unmanaged.passRetained(handle).toOpaque())
  } catch {
    fail(message, messageLength, "Core AI: \(error)")
    return nil
  }
}

@_cdecl("sydrix_coreai_run")
public func sydrix_coreai_run(
  _ handle: OpaquePointer, _ index: UInt32, _ slot: UInt32,
  _ message: UnsafeMutablePointer<CChar>?, _ messageLength: UInt32
) -> Int32 {
  guard #available(macOS 27.0, *) else { return 1 }
  let h = Unmanaged<Handle>.fromOpaque(UnsafeRawPointer(handle)).takeUnretainedValue()
  do {
    // The caller's thread has no autorelease pool of its own.
    try autoreleasepool { try h.run(Int(index), Int(slot)) }
    return 0
  } catch {
    fail(message, messageLength, "Core AI: \(error)")
    return 1
  }
}

@_cdecl("sydrix_coreai_close")
public func sydrix_coreai_close(_ handle: OpaquePointer?) {
  guard #available(macOS 27.0, *), let handle else { return }
  Unmanaged<Handle>.fromOpaque(UnsafeRawPointer(handle)).release()
}
