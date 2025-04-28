#include "Double.h"
#include<string>
#include "TNL/Backend/Macros.h"
namespace TNL {


/*   template<typename T>
      __cuda_callable__
      inline int floor(Arithmetics::Double<T> A){
         return Arithmetics::floor(A);
      }

  template<typename T>
      __cuda_callable__
      inline int ceil (Arithmetics::Double<T> A){
         return Arithmetics::ceil(A);
      }
*/

}
namespace std {
template< typename T >
string to_string(const TNL::Arithmetics::Double<T>& value) {
  // return value.to_string();
   //TODO: HOTFIX
   return std::to_string(to_T(value));
}
}
