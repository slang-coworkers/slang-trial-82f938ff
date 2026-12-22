// A static interface requirement whose name is also the name of an instance
// method must not be satisfied by forwarding the requirement's first parameter
// as the implicit `this` of that instance method. The witness here must fall
// back to the interface's default implementation, which reconstructs a value
// via `This.unpack` and then calls the instance method on it.
//
// Before the fix, the compiler synthesized a wrapper that passed the `Packed`
// argument directly as `this` of `Hit.value()`, producing invalid HLSL/CUDA
// and an internal assertion during SPIR-V generation.

//TEST(compute):COMPARE_COMPUTE_EX(filecheck-buffer=CHECK):-cpu -compute -shaderobj -output-using-type
//TEST(compute):COMPARE_COMPUTE_EX(filecheck-buffer=CHECK):-vk -compute -shaderobj -output-using-type

struct Packed
{
    uint instance;
    float2 uv;
}

interface IHit
{
    static This unpack(Packed p);
    float value() { return 0.0; }
    static float value(Packed p) { return This.unpack(p).value(); }
}

struct Hit : IHit
{
    uint instance;
    float2 uv;
    static This unpack(Packed p) { return { p.instance, p.uv }; }
    override float value() { return float(instance) + uv.x + uv.y; }
}

//TEST_INPUT: type_conformance Hit:IHit = 0

//TEST_INPUT:ubuffer(data=[0 0 0 0], stride=4):out,name=outputBuffer
RWStructuredBuffer<float> outputBuffer;

[numthreads(1, 1, 1)]
void computeMain(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    IHit hit = createDynamicObject<IHit>(0u, 0u);
    Packed p;
    p.instance = 1u;
    p.uv = float2(2.0, 3.0);
    outputBuffer[0] = hit.value(p);
    // CHECK: 6.0

    // The instance method through the same dynamic object still dispatches
    // to the override.
    outputBuffer[1] = Hit.unpack(p).value();
    // CHECK-NEXT: 6.0
}
