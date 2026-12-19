// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "models/deepseek/model.hpp"
#include "amiom/engine/codec.hpp"
#include "amiom/engine/fake_backend.hpp"

namespace amiom::test::engine {

// DeepSeek's fake description: the fake Model of the engine's tests (ByteCodec's ten specials,
// vocabulary 266).
inline const amiom::engine::FakeCodec& deepseek_fake() { return amiom::models::deepseek::fake_codec(); }

// Its fake logit layout: vocabulary 266, end id 1, held {0, 2}, markup '<', '/', '"' and ｜DSML｜.
inline const amiom::engine::FakeLogitLayout& deepseek_layout() {
    static const amiom::engine::FakeLogitLayout layout = amiom::engine::fake_logit_layout();
    return layout;
}

}  // namespace amiom::test::engine
